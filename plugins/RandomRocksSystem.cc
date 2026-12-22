#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include <ignition/gazebo/System.hh>
#include <ignition/gazebo/components/Model.hh>
#include <ignition/gazebo/components/Name.hh>
#include <ignition/gazebo/components/Pose.hh>
#include <ignition/math/Pose3.hh>
#include <ignition/plugin/Register.hh>

namespace caterpillar_arena
{

struct Crater
{
  double x;
  double y;
  double radius;
  double depth;
  double rim;
};

class RandomRocksSystem
  : public ignition::gazebo::System,
    public ignition::gazebo::ISystemConfigure,
    public ignition::gazebo::ISystemPreUpdate
{
public:
  void Configure(
      const ignition::gazebo::Entity & /*_entity*/,
      const std::shared_ptr<const sdf::Element> & /*_sdf*/,
      ignition::gazebo::EntityComponentManager & _ecm,
      ignition::gazebo::EventManager & /*_eventMgr*/) override
  {
    this->RandomizeRocks(_ecm);
  }

  void PreUpdate(
      const ignition::gazebo::UpdateInfo & /*_info*/,
      ignition::gazebo::EntityComponentManager & _ecm) override
  {
    // Safety fallback in case any model entity was created after world plugin Configure()
    if (!this->randomized)
    {
      this->RandomizeRocks(_ecm);
    }
  }

private:
  bool randomized{false};

  static double SandHeight(double x, double y)
  {
    double z = 0.30;
    if (x > 2.0)
    {
      const double blend = std::min(1.0, (x - 2.0) / 0.30);
      const double uneven =
          0.018 * std::sin(1.4 * x + 0.6 * y) * std::cos(1.3 * y)
          + 0.010 * std::cos(3.2 * x - 1.1 * y)
          + 0.005 * std::sin(6.5 * x) * std::sin(5.2 * y);
      z += blend * uneven;
    }
    return z;
  }

  void RandomizeRocks(ignition::gazebo::EntityComponentManager & _ecm)
  {
    std::vector<ignition::gazebo::Entity> obstacleRocks;
    std::vector<ignition::gazebo::Entity> excavationRocks;

    _ecm.Each<ignition::gazebo::components::Model, ignition::gazebo::components::Name>(
        [&](const ignition::gazebo::Entity & _entity,
            const ignition::gazebo::components::Model *,
            const ignition::gazebo::components::Name * _name) -> bool
        {
          if (_name->Data().rfind("obstacle_boulder_", 0) == 0)
          {
            obstacleRocks.push_back(_entity);
          }
          else if (_name->Data().rfind("excavation_boulder_", 0) == 0)
          {
            excavationRocks.push_back(_entity);
          }
          return true;
        });

    if (obstacleRocks.empty() && excavationRocks.empty())
    {
      return;
    }

    // Seed with random_device + high-resolution clock + PID so every launch differs
    std::random_device rd;
    const auto now = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    const auto pid = static_cast<uint64_t>(getpid());
    std::mt19937_64 rng(rd() ^ now ^ (pid << 17));

    const std::vector<Crater> craters = {
        {3.85, 3.70, 0.24, 0.13, 0.024},
        {4.35, 1.45, 0.23, 0.12, 0.022},
        {6.10, 2.75, 0.22, 0.11, 0.020},
        {8.15, 2.45, 0.23, 0.12, 0.022},  // Excavation Zone crater
    };

    std::vector<std::pair<double, double>> placed;

    auto sampleInZone = [&](
        double xMin, double xMax,
        double yMin, double yMax,
        double minRockSpacing,
        double minCraterClearance) -> std::pair<double, double>
    {
      std::uniform_real_distribution<double> distX(xMin, xMax);
      std::uniform_real_distribution<double> distY(yMin, yMax);
      double bestX = 0.5 * (xMin + xMax);
      double bestY = 0.5 * (yMin + yMax);
      double bestClear = -1.0;

      for (int attempt = 0; attempt < 600; ++attempt)
      {
        const double x = distX(rng);
        const double y = distY(rng);

        double minClr = 1e9;
        bool ok = true;
        for (const auto & c : craters)
        {
          const double d = std::hypot(x - c.x, y - c.y);
          minClr = std::min(minClr, d - c.radius);
          if (d < c.radius + minCraterClearance)
          {
            ok = false;
          }
        }

        for (const auto & p : placed)
        {
          const double d = std::hypot(x - p.first, y - p.second);
          minClr = std::min(minClr, d);
          if (d < minRockSpacing)
          {
            ok = false;
          }
        }
        if (ok)
        {
          return {x, y};
        }
        if (minClr > bestClear)
        {
          bestClear = minClr;
          bestX = x;
          bestY = y;
        }
      }
      return {bestX, bestY};
    };

    std::uniform_real_distribution<double> distYaw(0.0, 2.0 * M_PI);

    auto applyRandomPoses = [&](
        const std::vector<ignition::gazebo::Entity> & rocks,
        double xMin, double xMax,
        double yMin, double yMax,
        double minRockSpacing,
        double minCraterClearance)
    {
      for (const auto entity : rocks)
      {
        const auto [x, y] = sampleInZone(
            xMin, xMax, yMin, yMax, minRockSpacing, minCraterClearance);
        placed.emplace_back(x, y);

        const double z = SandHeight(x, y) - 0.005;
        const double yaw = distYaw(rng);

        ignition::math::Pose3d newPose(x, y, z, 0.0, 0.0, yaw);
        _ecm.SetComponentData<ignition::gazebo::components::Pose>(entity, newPose);
        _ecm.SetChanged(
            entity,
            ignition::gazebo::components::Pose::typeId,
            ignition::gazebo::ComponentState::OneTimeChange);

        const auto * nameComp = _ecm.Component<ignition::gazebo::components::Name>(entity);
        std::cout << "[RandomRocksSystem] "
                  << (nameComp ? nameComp->Data() : "rock")
                  << " -> (" << x << ", " << y << ", " << z << ") yaw=" << yaw << std::endl;
      }
    };

    // Obstacle Zone: wide interior randomization including center strip x in [3.0, 5.2]
    // while keeping >=0.65m wall clearance, >=1.15m between rocks, >=0.80m clear of craters
    applyRandomPoses(obstacleRocks, 2.50, 7.05, 0.65, 4.35, 1.15, 0.80);

    // Excavation Zone: X in [7.80, 8.65], Y in [0.55, 4.45], keep >=0.65m clear of Excavation crater
    applyRandomPoses(excavationRocks, 7.80, 8.65, 0.55, 4.45, 1.10, 0.65);

    this->randomized = true;
  }
};

}  // namespace caterpillar_arena

IGNITION_ADD_PLUGIN(
    caterpillar_arena::RandomRocksSystem,
    ignition::gazebo::System,
    caterpillar_arena::RandomRocksSystem::ISystemConfigure,
    caterpillar_arena::RandomRocksSystem::ISystemPreUpdate)

IGNITION_ADD_PLUGIN_ALIAS(
    caterpillar_arena::RandomRocksSystem,
    "caterpillar_arena::RandomRocksSystem")

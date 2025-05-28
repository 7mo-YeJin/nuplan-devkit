import logging
import os
from typing import Any, List, Optional, Tuple, Dict

from hydra.utils import instantiate
from omegaconf import DictConfig

from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.script.builders.metric_builder import build_metrics_engines
from nuplan.planning.script.builders.observation_builder import build_observations
from nuplan.planning.script.builders.planner_builder import build_planners
from nuplan.planning.script.builders.utils.utils_type import is_target_type
from nuplan.planning.simulation.callback.abstract_callback import AbstractCallback
from nuplan.planning.simulation.callback.metric_callback import MetricCallback
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.controller.abstract_controller import AbstractEgoController
from nuplan.planning.simulation.observation.abstract_observation import AbstractObservation
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner, PlannerInput
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.simulation.simulation import Simulation
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.simulation_time_controller.abstract_simulation_time_controller import (
    AbstractSimulationTimeController,
)
from nuplan.planning.utils.multithreading.worker_pool import WorkerPool

from e2e_core.data_interface.transforms.obs_transform import Make2D, MakeEgoCentric
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from e2e_core.data_interface.core_container import CoreContainer  

logger = logging.getLogger(__name__)


def build_simulations(
    cfg: DictConfig,
    worker: WorkerPool,
    callbacks: List[AbstractCallback],
    callbacks_worker: Optional[WorkerPool] = None,
    pre_built_planners: Optional[List[AbstractPlanner]] = None,
) -> List[SimulationRunner]:
    """
    Build simulations.
    :param cfg: DictConfig. Configuration that is used to run the experiment.
    :param callbacks: Callbacks for simulation.
    :param worker: Worker for job execution.
    :param callbacks_worker: worker pool to use for callbacks from sim
    :param pre_built_planners: List of pre-built planners to run in simulation.
    :return A dict of simulation engines with challenge names.
    """
    logger.info('Building simulations...')

    # Create Simulation object container
    simulations = list()

    # Retrieve scenarios
    logger.info('Extracting scenarios...')

    # Only allow simulation with NuPlanScenarioBuilder except when the NUPLAN_SIMULATION_ALLOW_ANY_BUILDER environment variable is set to a non-zero value.
    if not int(os.environ.get("NUPLAN_SIMULATION_ALLOW_ANY_BUILDER", "0")) and not is_target_type(
        cfg.scenario_builder, NuPlanScenarioBuilder
    ):
        raise ValueError(f"Simulation framework only runs with NuPlanScenarioBuilder. Got {cfg.scenario_builder}")

    scenario_filter = DistributedScenarioFilter(
        cfg=cfg,
        worker=worker,
        node_rank=int(os.environ.get("NODE_RANK", 0)),
        num_nodes=int(os.environ.get("NUM_NODES", 1)),
        synchronization_path=cfg.output_dir,
        timeout_seconds=cfg.distributed_timeout_seconds,
        distributed_mode=DistributedMode[cfg.distributed_mode],
    )
    scenarios = scenario_filter.get_scenarios()

    metric_engines_map = {}
    if cfg.run_metric:
        logger.info('Building metric engines...')
        metric_engines_map = build_metrics_engines(cfg=cfg, scenarios=scenarios)
        logger.info('Building metric engines...DONE')
    else:
        logger.info('Metric engine is disable')

    logger.info('Building simulations from %d scenarios...', len(scenarios))

    # Build a metric metadata file
    for scenario in scenarios:

        # Build planners
        if pre_built_planners is None:
            if 'planner' not in cfg.keys():
                raise KeyError('Planner not specified in config. Please specify a planner using "planner" field.')

            planners = build_planners(cfg.planner, scenario)
        else:
            planners = pre_built_planners

        # # ##################################### add core to decoder ##################
        # core = extract_core_for_scenario(scenario, no_egocentric=False, ego_idx=19)
        # # planners: List[AbstractPlanner] = [
        # #     CorePlannerWrapper(inner=p, core=core)
        # #     for p in planners
        # # ]

        # # Perception
        # observations: AbstractObservation = build_observations(cfg.observation, scenario=scenario)
        # observations = ObsWithCore(observations, core)
        
        # # ############################################################################

        for planner in planners:
            # Ego Controller
            ego_controller: AbstractEgoController = instantiate(cfg.ego_controller, scenario=scenario)

            # Simulation Manager
            simulation_time_controller: AbstractSimulationTimeController = instantiate(
                cfg.simulation_time_controller, scenario=scenario
            )

            # Perception
            observations: AbstractObservation = build_observations(cfg.observation, scenario=scenario)
            
            # Metric Engine
            metric_engine = metric_engines_map.get(scenario.scenario_type, None)
            if metric_engine is not None:
                stateful_callbacks = [MetricCallback(metric_engine=metric_engine, worker_pool=callbacks_worker)]
            else:
                stateful_callbacks = []

            if "simulation_log_callback" in cfg.callback:
                stateful_callbacks.append(
                    instantiate(cfg.callback["simulation_log_callback"], worker_pool=callbacks_worker)
                )

            # Construct simulation and manager
            simulation_setup = SimulationSetup(
                time_controller=simulation_time_controller,
                observations=observations,
                ego_controller=ego_controller,
                scenario=scenario,
            )

            simulation = Simulation(
                simulation_setup=simulation_setup,
                callback=MultiCallback(callbacks + stateful_callbacks),
                simulation_history_buffer_duration=cfg.simulation_history_buffer_duration,
            )
            simulations.append(SimulationRunner(simulation, planner))

    logger.info('Building simulations...DONE!')
    return simulations


# def extract_core_for_scenario(
#     scenario: NuPlanScenario,
#     no_egocentric: bool = False,
#     ego_idx: int = 19,
# ) -> CoreContainer:
#     from importlib import import_module
#     mod = import_module('data_import_nuplan.np_converter_core')
#     NuPlanExtractor = mod.NuPlanExtractor

#     config    = NuPlanExtractor.get_default_config()
#     extractor = NuPlanExtractor(config)
#     make2d    = Make2D()
#     make_ego  = MakeEgoCentric(ego_idx)

#     core = extractor.extract_data_from_dataset(scenario)
#     if not no_egocentric:
#         core = make2d(core)
#         core = make_ego(core)
#     return core


# class CorePlannerWrapper(AbstractPlanner):
#     """
#     把 CoreContainer 注入给原生 planner 的 wrapper。
#     同时 delegate 所有 AbstractPlanner 的抽象接口给 inner。
#     """

#     def __init__(self, inner: AbstractPlanner, core: CoreContainer):
#         super().__init__()
#         self.inner = inner
#         self.core  = core

#     @property
#     def name(self) -> str:
#         return self.inner.name

#     @property
#     def observation_type(self):
#         return self.inner.observation_type
    
#     def initialize(self, scenario: Any, *args: Any, **kwargs: Any) -> Any:
#         # 完全转给内部 planner
#         return self.inner.initialize(scenario, *args, **kwargs)

#     def compute_planner_trajectory(self, planner_input: PlannerInput) -> Any:
#         trajectories, model_condition = self.inner.compute_planner_trajectory(planner_input)
#         model_condition["core"] = self.core
#         return trajectories, model_condition


    # def plan(
    #     self,
    #     iteration: int,
    #     frequency: float,
    #     history: Any,
    #     observations: Any,
    #     *args: Any,
    #     **kwargs: Any
    # ) -> Tuple[Any, dict]:
    #     # 调用原生 planner
    #     trajectories, model_condition = self.inner.plan(
    #         iteration, frequency, history, observations, *args, **kwargs
    #     )

    #     # 注入 core
    #     model_condition["core"] = self.core

    #     return trajectories, model_condition


# class ObsWithCore(AbstractObservation):
#     """
#     Wrap an existing AbstractObservation and inject `core` into the
#     dict returned by get_observation().
#     """
#     def __init__(self, inner: AbstractObservation, core: CoreContainer):
#         self._inner = inner
#         self._core = core

#     @property
#     def observation_type(self) -> str:
#         # 一定要把这一项代理过去
#         return self._inner.observation_type

#     def initialize(self) -> None:
#         return self._inner.initialize()

#     def reset(self) -> None:
#         return self._inner.reset()

#     def update_observation(self) -> None:
#         return self._inner.update_observation()

#     def get_observation(self) -> Dict[str, Any]:
#         inputs = self._inner.get_observation()
#         # inputs["core"] = self._core
#         setattr(inputs, 'core', self._core)
#         return inputs

#     def __call__(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
#         inputs = self._inner(*args, **kwargs)
#         inputs["core"] = self._core
#         return inputs

#     def __getattr__(self, name: str) -> Any:
#         # 其他所有属性和方法都委托给 _inner
#         return getattr(self._inner, name)
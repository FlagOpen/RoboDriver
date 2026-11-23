import asyncio
import time
from dataclasses import asdict, dataclass
from pprint import pformat
from typing import List

import cv2
import logging_mp
from lerobot.robots import RobotConfig
from lerobot.teleoperators import TeleoperatorConfig

from robodriver.core.coordinator import Coordinator
from robodriver.core.disturbance import ActionDisturbance, DisturbanceConfig
from robodriver.core.monitor import Monitor
from robodriver.core.simulator import SimulatorConfig
from robodriver.core.simulator import Simulator

from robodriver.robots.daemon import Daemon

# from operating_platform.robot.robots.configs import RobotConfig
from robodriver.teleoperators.utils import make_teleoperator_from_config
from robodriver.utils import parser
from robodriver.utils.constants import DEFAULT_FPS
from robodriver.utils.import_utils import register_third_party_devices
from robodriver.utils.utils import git_branch_log

# from lerobot.teleoperators import make_teleoperator_from_config

logging_mp.basic_config(level=logging_mp.INFO)
logger = logging_mp.get_logger(__name__)

async def upload_rgb_preview(coordinator: Coordinator, name: str, image) -> None:
    """Convert RGB to BGR and upload using the existing CPU JPEG preview path."""
    bgr = await asyncio.to_thread(cv2.cvtColor, image, cv2.COLOR_RGB2BGR)
    await coordinator.update_stream_async(name, bgr)


def preview_task_done(task: asyncio.Task) -> None:
    if not task.cancelled():
        error = task.exception()
        if error is not None:
            logger.warning("Web preview upload failed: %s", error)


@dataclass
class ControlPipelineConfig:
    robot: RobotConfig
    teleop: TeleoperatorConfig | None = None
    sim: SimulatorConfig | None = None

    @classmethod
    def __get_path_fields__(cls) -> List[str]:
        """This enables the parser to load config from the policy using `--policy.path=local/dir`"""
        return ["control.policy"]


@parser.wrap()
async def async_main(cfg: ControlPipelineConfig):
    logger.info(pformat(asdict(cfg)))

    if "ros2" in cfg.robot.type or "mix" in cfg.robot.type or (cfg.teleop is not None and "ros2" in cfg.teleop.type):
        from robodriver.core.ros2thread import ROS2_NodeManager
        ros2_manager = ROS2_NodeManager()
    else:
        ros2_manager = None

    # robot = make_robot_from_config(cfg.robot)
    teleop = (
        make_teleoperator_from_config(cfg.teleop) if cfg.teleop is not None else None
    )
    # sim = Simulator(backend=cfg.sim.backend, show_viewer=cfg.sim.show_viewer, arm_config=cfg.sim.arm_config, urdf_path = cfg.sim.urdf_path, mjcf_path=cfg.sim.mjcf_path) if cfg.sim is not None and (cfg.sim.arm_config is not None or cfg.sim.urdf_path is not None or cfg.sim.mjcf_path is not None) else None
    sim = Simulator(cfg.sim) if cfg.sim is not None and cfg.sim.xml_path is not None else None
    if sim is not None:
        sim.start()

    observation_sim = None

    daemon = Daemon(cfg.robot, fps=DEFAULT_FPS)

    disturbance_config = getattr(cfg.robot, "disturbance", DisturbanceConfig())
    disturbance = ActionDisturbance(disturbance_config)

    monitor = Monitor(daemon)
    monitor.start()

    coordinator = Coordinator(daemon, teleop)
    await coordinator.start()

    coordinator.stream_info(daemon.cameras_info)
    if sim is not None:
        coordinator.stream_info_add("image_sim", 21)
    await coordinator.update_stream_info_to_server()

    if "ros2" in cfg.robot.type or "mix" in cfg.robot.type:
        ros2_manager.add_node(daemon.robot.get_node())
    if (cfg.teleop is not None and "ros2" in cfg.teleop.type):
        ros2_manager.add_node(teleop.get_node())
    if "ros2" in cfg.robot.type or "mix" in cfg.robot.type or (cfg.teleop is not None and "ros2" in cfg.teleop.type):
        ros2_manager.start()
    
    daemon.start()
    disturbance.start()
    if teleop is not None:
        teleop.connect()

    astribot_preview = cfg.robot.type.startswith("astribott1_aio_")
    preview_tasks: dict[str, asyncio.Task] = {}
    loop_count = 0
    loop_started_at = time.monotonic()
    update_duration = 0.0
    preview_duration = 0.0
        
    try:
        while True:
            tick_start = time.monotonic()
            # update() sleeps to hold DEFAULT_FPS; run it off the event loop so preview uploads keep flowing.
            await asyncio.to_thread(daemon.update)
            observation = daemon.get_observation()

            if teleop is not None:
                action = teleop.get_action()
                action = disturbance.apply(action)
                daemon.set_obs_action(action)
                daemon.set_pre_action(action)
            else:
                action = daemon.robot.get_action()
                action = disturbance.apply(action)
                daemon.set_obs_action(action)
                # AIO robots normally mirror their leader in hardware and must
                # not receive actions from RoboDriver. Only send while an
                # explicit disturbance is active.
                if disturbance.is_active:
                    daemon.robot.send_action(action)

            if sim is not None:
                sim.send_action(action, prefix="leader_", suffix=".pos")
                observation_sim = sim.get_render_image()

            update_duration += time.monotonic() - tick_start
            preview_start = time.monotonic()
            if astribot_preview:
                if observation is not None:
                    for key, image in observation.items():
                        if "image" in key and "depth" not in key:
                            previous = preview_tasks.get(key)
                            if previous is None or previous.done():
                                task = asyncio.create_task(upload_rgb_preview(coordinator, key, image))
                                task.add_done_callback(preview_task_done)
                                preview_tasks[key] = task
                preview_duration += time.monotonic() - preview_start
                loop_count += 1
                if loop_count >= 200:
                    elapsed = time.monotonic() - loop_started_at
                    logger.info(
                        "[主循环耗时] %.1fHz; 采集/动作 %.1fms; 预览调度 %.1fms",
                        loop_count / elapsed, update_duration * 1000 / loop_count,
                        preview_duration * 1000 / loop_count,
                    )
                    loop_count = 0
                    loop_started_at = time.monotonic()
                    update_duration = 0.0
                    preview_duration = 0.0
                await asyncio.sleep(0)
                continue

            tasks = []
            if observation is not None:
                for key in observation:
                    if "image" in key and "depth" not in key:
                        img = cv2.cvtColor(observation[key], cv2.COLOR_RGB2BGR)
                        # name = key[len("observation.images."):]
                        tasks.append(coordinator.update_stream_async(key, img))
                        # cv2.imshow(key, img)
            
            if observation_sim is not None:
                observation_sim = cv2.cvtColor(observation_sim, cv2.COLOR_RGB2BGR)
                tasks.append(coordinator.update_stream_async("image_sim", observation_sim))
                # cv2.imshow("image_sim", observation_sim)
            
            if tasks:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*tasks, return_exceptions=True), timeout=0.2
                    )
                except asyncio.TimeoutError:
                    pass

            
            else:
                logger.warning("observation is none")
            
            # cv2.waitKey(1)
            await asyncio.sleep(0)
    except KeyboardInterrupt:
        logger.info("coordinator and daemon stop")
    finally:
        for task in preview_tasks.values():
            task.cancel()
        if preview_tasks:
            await asyncio.gather(*preview_tasks.values(), return_exceptions=True)
        daemon.stop()
        disturbance.stop()
        if sim is not None:
            sim.stop()
        if ros2_manager is not None:
            ros2_manager.stop()
        await coordinator.stop()


def main():
    git_branch_log()

    register_third_party_devices()
    logger.info(f"Registered robot types: {list(RobotConfig._choice_registry.keys())}")
    logger.info(
        f"Registered teleoperator types: {list(TeleoperatorConfig._choice_registry.keys())}"
    )

    asyncio.run(async_main())


if __name__ == "__main__":
    main()

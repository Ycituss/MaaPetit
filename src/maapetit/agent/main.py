import io
import os
from pathlib import Path
import sys

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if isinstance(sys.stderr, io.TextIOWrapper):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from maapetit.agent.runtime_paths import data_directory
from maapetit.paths import app_root

project_dir = app_root()
data_dir = data_directory(project_dir)

if not os.environ.get("MAAFW_BINARY_PATH"):
    for maafw_dir in (project_dir / "maafw", Path.cwd() / "maafw"):
        if maafw_dir.is_dir():
            os.environ["MAAFW_BINARY_PATH"] = str(maafw_dir)
            break

from maa.agent.agent_server import AgentServer
from maa.tasker import Tasker

from maapetit.agent.log_rotation import configure_agent_log_rotation

import maapetit.agent.action.album_sync
import maapetit.agent.action.auto_recovery
import maapetit.agent.action.bazaar_bridge_fishing
import maapetit.agent.action.beachcombing
import maapetit.agent.action.claim_tasks
import maapetit.agent.action.close_game
import maapetit.agent.action.coastal_fishing
import maapetit.agent.action.coastal_route_test
import maapetit.agent.action.cooking
import maapetit.agent.action.custom_movement
import maapetit.agent.action.daily_config
import maapetit.agent.action.daily_tasks
import maapetit.agent.action.exploration
import maapetit.agent.action.flower_placement
import maapetit.agent.action.game_key
import maapetit.agent.action.glenn_food
import maapetit.agent.action.glenn_sell
import maapetit.agent.action.inland_lake_fishing
import maapetit.agent.action.pond_route
import maapetit.agent.action.island_map
import maapetit.agent.action.item_labels
import maapetit.agent.action.map_player_locate
import maapetit.agent.action.minimap_goto
import maapetit.agent.action.motion_calibrate_action
import maapetit.agent.action.npc_chat
import maapetit.agent.action.open_meteors
import maapetit.agent.action.recipe_explore
import maapetit.agent.action.recipe_hint
import maapetit.agent.action.shop_bulk_buy
import maapetit.agent.action.shop_item_scan
import maapetit.agent.action.star_visit
import maapetit.agent.action.start_game
import maapetit.agent.action.tree_chopping
import maapetit.agent.next.wiring.album_scan  # refactored edition (maapetit.agent.next)
import maapetit.agent.next.wiring.bag_scan  # refactored edition (maapetit.agent.next)
import maapetit.agent.next.wiring.cooking_inventory_scan  # refactored edition (maapetit.agent.next)
import maapetit.agent.next.wiring.cooking_recipe_scan  # refactored edition (maapetit.agent.next)
import maapetit.agent.next.wiring.cooking_auto_cook  # refactored edition (maapetit.agent.next)
import maapetit.agent.recognition.ui_template


def main():
    agent_log_dir = data_dir / "debug" / "agent"
    agent_log_dir.mkdir(parents=True, exist_ok=True)
    Tasker.set_log_dir(str(agent_log_dir))
    configure_agent_log_rotation(agent_log_dir, Tasker.set_log_dir)
    if len(sys.argv) < 2:
        print("Usage: python main.py <socket_id>")
        print("socket_id is provided by AgentIdentifier.")
        sys.exit(1)
    socket_id = sys.argv[-1]
    if not AgentServer.start_up(socket_id):
        raise RuntimeError("AgentServer failed to start")
    if os.environ.get("MAAPETIT_NOTIFY_READY") == "1":
        print("MAAPETIT_AGENT_READY", flush=True)
    AgentServer.join()
    AgentServer.shut_down()


if __name__ == "__main__":
    main()

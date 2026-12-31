import io
import os
from pathlib import Path
import sys

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if isinstance(sys.stderr, io.TextIOWrapper):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from obsyc.agent.runtime_paths import data_directory
from obsyc.paths import app_root

project_dir = app_root()
data_dir = data_directory(project_dir)

if not os.environ.get("OBSYCFW_BINARY_PATH"):
    for obsycfw_dir in (project_dir / "obsycfw", Path.cwd() / "obsycfw"):
        if obsycfw_dir.is_dir():
            os.environ["OBSYCFW_BINARY_PATH"] = str(obsycfw_dir)
            break

from obsyc.agent.agent_server import AgentServer
from obsyc.tasker import Tasker

from obsyc.agent.log_rotation import configure_agent_log_rotation

import obsyc.agent.action.auto_recovery
import obsyc.agent.action.bazaar_bridge_fishing
import obsyc.agent.action.beachcombing
import obsyc.agent.action.claim_tasks
import obsyc.agent.action.close_game
import obsyc.agent.action.coastal_fishing
import obsyc.agent.action.coastal_route_test
import obsyc.agent.action.custom_movement
import obsyc.agent.action.daily_config
import obsyc.agent.action.daily_tasks
import obsyc.agent.action.exploration
import obsyc.agent.action.flower_placement
import obsyc.agent.action.game_key
import obsyc.agent.action.glenn_food
import obsyc.agent.action.glenn_sell
import obsyc.agent.action.inland_lake_fishing
import obsyc.agent.action.pond_route
import obsyc.agent.action.island_map
import obsyc.agent.action.map_player_locate
import obsyc.agent.action.minimap_goto
import obsyc.agent.action.motion_calibrate_action
import obsyc.agent.action.music_play
import obsyc.agent.action.npc_chat
import obsyc.agent.action.npc_visit
import obsyc.agent.action.open_meteors
import obsyc.agent.action.recipe_explore
import obsyc.agent.action.recipe_hint
import obsyc.agent.action.shop_bulk_buy
import obsyc.agent.action.shop_item_scan
import obsyc.agent.action.star_visit
import obsyc.agent.action.start_game
import obsyc.agent.action.tree_chopping
import obsyc.agent.action.tree_chopping_pickup
import obsyc.agent.album.wiring.album_scan  # refactored edition (obsyc.agent.layers)
import obsyc.agent.backpack.wiring.backpack_scan  # refactored edition (obsyc.agent.layers)
import obsyc.agent.neighbors.wiring.neighbor_scan  # refactored edition (obsyc.agent.layers)
import obsyc.agent.cooking.wiring.inventory_scan  # refactored edition (obsyc.agent.layers)
import obsyc.agent.cooking.wiring.recipe_scan  # refactored edition (obsyc.agent.layers)
import obsyc.agent.cooking.wiring.auto_cook  # refactored edition (obsyc.agent.layers)
import obsyc.agent.cooking.wiring.value_cook  # refactored edition (obsyc.agent.layers)
import obsyc.agent.crafting.wiring.craft_queue  # refactored edition (obsyc.agent.layers)
import obsyc.agent.recognition.ui_template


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
    if os.environ.get("OBSYC_NOTIFY_READY") == "1":
        print("OBSYC_AGENT_READY", flush=True)
    AgentServer.join()
    AgentServer.shut_down()


if __name__ == "__main__":
    main()

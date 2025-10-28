import yaml, pygame, time, sys, os
from pong_env import PongNumericEnv
from train_and_play import train, play
from dqn_agent import build_agents

def resource_path(rel_path: str) -> str:
    if hasattr(sys, "_MEIPASS"):  
        return os.path.join(sys._MEIPASS, rel_path)
    return os.path.join(os.path.abspath("."), rel_path)

def load_config(path="config.yaml"):
    with open(resource_path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def run_program():
    config = load_config("config.yaml")
    env = PongNumericEnv(config, render_mode=True)

    while pygame and pygame.get_init():
        env.render()
        time.sleep(config["env"]["dt"])
    
        if getattr(env, "trigger_train", False):
            agent_r, agent_l = build_agents(config, env)
            train(config, env, agent_r)

            env.trigger_train = False
            env.training_ui = None

            play(config, env, agent_r, agent_l, continuous=True)

if __name__ == "__main__":
    run_program()

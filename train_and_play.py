import time
from dqn_agent import ReplayBuffer

# both paddles use the same agent architecture
def train(config, env, agent):
    replay = ReplayBuffer(capacity=config["agent"]["replay_capacity"], obs_dim=env.obs_dim)

    env.training_running = True
    env.cancel_training = False
    env.player_mode_left = "AI"

    # UI status for progress bar
    env.training_ui = {
        "iterations": config["run"]["iterations"],
        "it": 0
    }
    # read parameters from UI, with fallbacks to config values
    try:
        iterations = int(env.ui_inputs["iterations"]["value"])
    except Exception:
        iterations = config["run"]["iterations"]
    env.training_ui["iterations"] = iterations

    decay_iterations = max(1, int(0.9 * iterations))  # 90 % of iterations for ε-decay, 10 % of iterations with ε=ε_end
    
    def epsilon_for_iteration(it):
        start = float(env.ui_inputs["epsilon"]["value"])
        end = config["agent"]["epsilon_end"]
        decay = decay_iterations
        if it >= decay: 
            return end
        return end + (start - end) * (1 - it / decay)   # linear interpolation

    cancel_training_msg = "---------- Training cancelled ----------"
    for it in range(1, iterations + 1):
        if env.cancel_training:
            _log_lines(env, cancel_training_msg)
            break
        obs_r = env.reset(match_reset=True)
        try:    # read parameters from UI
            config["env"]["reward_hit"]  = float(env.ui_inputs["reward_hit"]["value"])
            config["env"]["reward_goal"] = float(env.ui_inputs["reward_goal"]["value"])
            config["env"]["reward_miss"] = float(env.ui_inputs["reward_miss"]["value"])
        except Exception:
            pass
        it_reward = 0.0
        for _ in range(config["run"]["steps_per_it"]):
            if env.cancel_training:
                _log_lines(env, cancel_training_msg)
                break
            eps = epsilon_for_iteration(it)
            a_r = agent.act(obs_r, eps)
            a_l = agent.act(env.obs_left_view(), eps)
            obs2, r, done, info = env.step((a_r,a_l))
            replay.add(obs_r, a_r, r, obs2, done)   # store gathered experience in replay buffer
            obs_r = obs2
            it_reward += r

            # gather experiences as a warump phase before training
            if replay.size >= config["agent"]["warmup_steps"] and replay.size >= config["agent"]["batch_size"]:
                batch = replay.sample(config["agent"]["batch_size"])
                agent.update(batch)

            if done: break

        # Log progress
        if it % config["run"]["print_every"] == 0 or it == 1:
            _log_lines(env, f"it.{it:5d} r={it_reward:+6.2f} ε={eps:.3f} replay={replay.size:5d}")
                
        # Update UI progress bar
        env.training_ui.update({"it": it})
        env.render()
            
    env.training_running = False
    env.cancel_training = False

def play(config, env, agent_r, agent_l, continuous: bool = False):
    obs_r = env.reset(match_reset=True)
    while True:
        if getattr(env, "trigger_train", False):
            return

        # both agents play with ε=0 (no exploration)
        # left agent can be played by a palyer
        a_r = agent_r.act(obs_r, epsilon=0.0)
        if getattr(env, "player_mode_left", "AI") == "Playing":
            obs_r, r, done, info = env.step(a_r)
        else:
            a_l = agent_l.act(env.obs_left_view(), epsilon=0.0)
            obs_r, r, done, info = env.step((a_r, a_l))
        env.render()
        time.sleep(config["env"]["dt"])

        if done:
            l = info['score_left']
            r = info['score_right']
            _log_lines(env, f"{'winner' if l > r else 'loser '} {l:2d} : {r:2d} {'winner' if l < r else 'loser'}")

            if not continuous or getattr(env, "trigger_train", False):
                return
            delay_after_game = config["env"]["dt"] * 30
            time.sleep(delay_after_game)
            obs_r = env.reset(match_reset=True)

# log a message in the console space of the game window
def _log_lines(env, msg):
    if hasattr(env, "log_lines"):
        env.log_lines.append(msg)
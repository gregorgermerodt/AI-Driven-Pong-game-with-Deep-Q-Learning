import numpy as np
from typing import Tuple, Union, Optional
try:
    import pygame
except Exception:
    pygame = None

class PongNumericEnv:
    # possible actions of the paddles (UP, STAY, DOWN)
    action_space_n = 3
    # inputs of the pong game [bx, by, vx, vy, py_right, py_left]
    # ball position (x,y), ball velocity (x,y), paddle y-positions (right, left)
    obs_dim = 6

    def __init__(self, config, render_mode: bool = False):
        self.config = config
        self.render_mode = render_mode
        self._screen = None
        self._scale = 500

        # mode and controls
        self.player_mode_left = "AI"   # "AI" | "Playing"
        self._keys = {"up": False, "down": False}

        # training log
        self.log_lines = []

        # game states
        self.training_ui = None  # set by training
        self.trigger_train = False
        self.training_running = False
        self.cancel_training = False
        self.speed_factor = 1.0
        self.points_min, self.points_max = 1, 21

        # UI inputs of the toolbar
        self.ui_inputs = {
            "epsilon":     {"label": "Epsilon (ε):",    "value": self.config["agent"]["epsilon_start"], "text": None, "rect": None, "active": False, "ptype": float},
            "reward_hit":  {"label": "Reward (r) hit:", "value": self.config["env"]["reward_hit"],      "text": None, "rect": None, "active": False, "ptype": float},
            "reward_goal": {"label": "Reward goal:",    "value": self.config["env"]["reward_goal"],     "text": None, "rect": None, "active": False, "ptype": float},
            "reward_miss": {"label": "Reward miss:",    "value": self.config["env"]["reward_miss"],     "text": None, "rect": None, "active": False, "ptype": float},
            "iterations":  {"label": "Iterations:",     "value": self.config["run"]["iterations"],      "text": None, "rect": None, "active": False, "ptype": int},
        }
        self.ui_rects = {}  # used for event handling of the UI elements

        self.reset(match_reset=True)

        # prepare rendering
        if self.render_mode and pygame is not None:
            pygame.init()
            toolbar_padding = 400
            log_panel_padding = 450
            self._screen = pygame.display.set_mode(
                (int(self.config["env"]["field_w"] * self._scale) + toolbar_padding + log_panel_padding,
                 int(self.config["env"]["field_h"] * self._scale))
            )
            pygame.display.set_caption("Pong")
            self._font = pygame.font.SysFont(None, 30)

            # Toolbar-Layout
            self._toolbar_pad = 8
            self._toolbar_gap = 8
            self._toolbar_row_h = 36

    def _draw_button(self, screen, x, y, w, h, label, active=False):
        rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(screen, (80, 80, 80) if not active else (100, 100, 100), rect, border_radius=6)
        surf = self._font.render(label, True, (255, 255, 255))
        screen.blit(surf, (rect.x + (rect.w - surf.get_width()) // 2, rect.y + (rect.h - surf.get_height()) // 2))
        return rect

    # ----------------------- RL logic -----------------------
    def reset(self, match_reset: bool = False) -> np.ndarray:
        if match_reset:
            self.score_left = 0
            self.score_right = 0

        # ball in the middle with random direction
        self.bx = 0.0
        self.by = 0.0
        ang = np.random.uniform(-0.8, 0.8)
        self.vx = np.cos(ang) * self.config["env"]["ball_speed"] * np.sign(np.random.randn())
        self.vy = np.sin(ang) * self.config["env"]["ball_speed"]

        # paddles in the middle
        self.py_right = 0.0
        self.py_left = 0.0

        self.t = 0  # time step counter
        return self._obs_right_view()

    # 
    def step(self, action_right: Union[int, Tuple[int, int]], action_left: Optional[int] = None):
        # right paddle always by AI
        if isinstance(action_right, tuple):
            ac_r, given_a_l = action_right
        else:
            ac_r = action_right
            given_a_l = action_left

        # left paddle by AI or player
        if getattr(self, "player_mode_left", "AI") == "Playing":
            ac_l = self._player_action_left()
        else:
            ac_l = given_a_l

        self.py_right = self._move_paddle(self.py_right, ac_r)
        self.py_left = self._move_paddle(self.py_left, ac_l)

        dt = self.config["env"]["dt"] * getattr(self, "speed_factor", 1.0)

        # ball
        self.bx += self.vx * dt
        self.by += self.vy * dt

        # upper and lower wall
        if abs(self.by) > self._half_h():
            self.by = np.sign(self.by) * self._half_h()
            self.vy *= -1

        reward_r = self.config["env"]["step_penalty"]
        reward_l = self.config["env"]["step_penalty"]

        # Check collision/goal on the right side of the field
        # If the ball hits the paddle: bounce back, adjust vertical velocity, give hit reward
        # If it misses: left player scores, assign rewards, reset ball, possibly end match
        # Always return observation, reward for right agent, done flag, and updated scores
        px_r = self._half_w() - self.config["env"]["paddle_thickness"]
        if self.vx > 0 and self.bx >= px_r:
            if self._paddle_hit(self.by, self.py_right):
                self.bx = px_r
                self.vx *= -1
                offset = (self.by - self.py_right) / (self.config["env"]["paddle_h"] / 2 + 1e-6)
                self.vy += 0.5 * offset * self.config["env"]["ball_speed"]
                reward_r += self.config["env"]["reward_hit"]
            else:
                reward_r += self.config["env"]["reward_miss"]
                reward_l += self.config["env"]["reward_goal"]
                self.score_left += 1
                done = self._check_match_over()
                self._reset_ball(towards_right=False)
                return self._obs_right_view(), float(reward_r), done, {
                    "score_left": self.score_left, "score_right": self.score_right, "goal": "left"
                }

        # handle left paddle edge
        px_l = -self._half_w() + self.config["env"]["paddle_thickness"]
        if self.vx < 0 and self.bx <= px_l:
            if self._paddle_hit(self.by, self.py_left):
                self.bx = px_l
                self.vx *= -1
                offset = (self.by - self.py_left) / (self.config["env"]["paddle_h"] / 2 + 1e-6)
                self.vy += 0.5 * offset * self.config["env"]["ball_speed"]
                reward_l += self.config["env"]["reward_hit"]
            else:
                reward_l += self.config["env"]["reward_miss"]
                reward_r += self.config["env"]["reward_goal"]
                self.score_right += 1
                done = self._check_match_over()
                self._reset_ball(towards_right=True)
                return self._obs_right_view(), float(reward_r), done, {
                    "score_left": self.score_left, "score_right": self.score_right, "goal": "right"
                }

        return self._obs_right_view(), float(reward_r), False, {
            "score_left": self.score_left, "score_right": self.score_right
        }

    # # ----------------------- helpers -----------------------
    def _paddle_hit(self, ball_y, paddle_y):
        return (paddle_y - self.config["env"]["paddle_h"] / 2 <= ball_y <= paddle_y + self.config["env"]["paddle_h"] / 2)
    
    def _move_paddle(self, py: float, action: int) -> float:
        dt = self.config["env"]["dt"] * getattr(self, "speed_factor", 1.0)
        dy = 0.0
        if action == 0:
            dy = self.config["env"]["paddle_speed"] * dt
        elif action == 2:
            dy = -self.config["env"]["paddle_speed"] * dt
        return float(np.clip(py + dy, -self._half_h() + self.config["env"]["paddle_h"] / 2,
                             self._half_h() - self.config["env"]["paddle_h"] / 2))

    def _player_action_left(self):
        # Up -> 2, Down -> 0, else 1
        if self._keys["up"] and not self._keys["down"]:
            return 2
        if self._keys["down"] and not self._keys["up"]:
            return 0
        return 1

    def _reset_ball(self, towards_right: bool):
        self.bx = 0
        self.by = 0
        ang = np.random.uniform(-0.6, 0.6)
        dir_sign = 1 if towards_right else -1
        self.vx = dir_sign * abs(np.cos(ang)) * self.config["env"]["ball_speed"]
        self.vy = np.sin(ang) * self.config["env"]["ball_speed"]

    def _check_match_over(self):
        return self.score_left >= self.config["env"]["points_to_win"] or self.score_right >= self.config["env"]["points_to_win"]

    # returns the state of the game from the perspective of the right paddle
    def _obs_right_view(self):
        return np.array([
            self.bx / self._half_w(),
            self.by / self._half_h(),
            self.vx / self.config["env"]["ball_speed"],
            self.vy / self.config["env"]["ball_speed"],
            self.py_right / self._half_h(),
            self.py_left / self._half_h()
        ], dtype=np.float32)

    # returns the state of the game from the perspective of the left paddle
    def obs_left_view(self):
        return np.array([
            -self.bx / self._half_w(),
            self.by / self._half_h(),
            -self.vx / self.config["env"]["ball_speed"],
            self.vy / self.config["env"]["ball_speed"],
            self.py_left / self._half_h(),
            self.py_right / self._half_h()
        ], dtype=np.float32)
    
    def _half_w(self): return self.config["env"]["field_w"] / 2
    def _half_h(self): return self.config["env"]["field_h"] / 2

    # ----------------------- Render -----------------------
    def render(self):
        if not self.render_mode or pygame is None:
            return

        # --- event handling ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                self._screen = None
                return 
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                pygame.quit()
                self._screen = None
                return 

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos

                # buttons
                r = self.ui_rects
                if r.get("btn_speed_minus") and r["btn_speed_minus"].collidepoint(mx, my):
                    self.speed_factor = max(0.1, round(self.speed_factor - 0.5, 1))
                if r.get("btn_speed_plus") and r["btn_speed_plus"].collidepoint(mx, my):
                    if self.speed_factor == 0.1:
                        self.speed_factor = min(10.0, round(self.speed_factor + 0.4, 1))
                    else:
                        self.speed_factor = min(10.0, round(self.speed_factor + 0.5, 1))
                if r.get("btn_points_minus") and r["btn_points_minus"].collidepoint(mx, my):
                    self.config["env"]["points_to_win"] = max(self.points_min, self.config["env"]["points_to_win"] - 1)
                if r.get("btn_points_plus") and r["btn_points_plus"].collidepoint(mx, my):
                    self.config["env"]["points_to_win"] = min(self.points_max, self.config["env"]["points_to_win"] + 1)
                if r.get("btn_train") and r["btn_train"].collidepoint(mx, my):
                    if self.training_running:
                        self.cancel_training = True
                    else:
                        self.trigger_train = True

                # --- toggle button mode ---
                if r.get("btn_mode") and r["btn_mode"].collidepoint(mx, my):
                    self.player_mode_left = "AI" if self.player_mode_left == "Playing" else "Playing"

                # activate input fields by clicking and commit by clicking outside
                for key in ["epsilon", "reward_hit", "reward_goal", "reward_miss", "iterations"]:
                    field = self.ui_inputs[key]
                    was_active = field["active"]
                    rect = self.ui_rects.get(f"inp_{key}")
                    field["active"] = (rect is not None and rect.collidepoint(mx, my))
                    if field["active"] and not was_active:
                        # start editing
                        field["text"] = str(field["value"])
                    if not field["active"] and was_active:
                        # commit
                        try:
                            if field["text"] is not None:
                                field["value"] = field["ptype"](field["text"])
                        except Exception:
                            pass
                        finally:
                            field["text"] = None

            # key presses for player control and text input
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_UP, pygame.K_w):
                    self._keys["up"] = True
                if event.key in (pygame.K_DOWN, pygame.K_s):
                    self._keys["down"] = True
                
                for key in ["epsilon", "reward_hit", "reward_goal", "reward_miss", "iterations"]:
                    field = self.ui_inputs[key]
                    if field.get("active"):
                        if event.key == pygame.K_BACKSPACE:
                            # delete last character
                            field["text"] = (field.get("text") or "")[:-1]
                        elif event.key == pygame.K_RETURN:
                            # commit (apply and deactivate field)
                            try:
                                if field["text"] is not None:
                                    field["value"] = field["ptype"](field["text"])
                            except Exception:
                                pass
                            finally:
                                field["active"] = False
                                field["text"] = None
                        else:
                            # append printable character
                            if event.unicode and event.unicode.isprintable():
                                field["text"] = (field.get("text") or "") + event.unicode
                                
            elif event.type == pygame.KEYUP:
                if event.key in (pygame.K_UP, pygame.K_w):
                    self._keys["up"] = False
                if event.key in (pygame.K_DOWN, pygame.K_s):
                    self._keys["down"] = False

        # draw
        screen = self._screen
        screen.fill((0, 0, 0))
        w, h = screen.get_size()

        # the left part is the game field
        field_w = int(self.config["env"]["field_w"] * self._scale)
        field_rect = pygame.Rect(0, 0, field_w, h)

        # the right part is the log panel and the toolbar
        right_w = w - field_w
        tb_x    = field_rect.right                # Toolbar & Log starten rechts vom Spielfeld
        log_w   = right_w // 2                    # linke Hälfte: Log-Panel
        tb_w    = right_w - log_w                 # rechte Hälfte: Toolbar (Rest)
        log_x   = tb_x                            # Log-Panel beginnt direkt rechts vom Spielfeld
        tb_x    = log_x + log_w                   # Toolbar beginnt rechts neben dem Log-Panel

        # toolbar
        pygame.draw.rect(screen, (25, 25, 25), (tb_x, 0, tb_w, h))

        # log panel
        pygame.draw.rect(screen, (15, 15, 15), (log_x, 0, log_w, h))
        font = pygame.font.SysFont("monospace", 16)
        padding = 8
        y_offset = padding

        # header
        header = font.render("Training Log", True, (200, 200, 50))
        screen.blit(header, (log_x + padding, y_offset))
        y_offset += header.get_height() + 4

        # maximum lines of the log panel
        max_lines = max(1, (h - y_offset - padding) // (font.get_height() + 2))
        for line in self.log_lines[-max_lines:]:
            txt = font.render(line, True, (0, 255, 0))
            screen.blit(txt, (log_x + padding, y_offset))
            y_offset += font.get_height() + 2

        # base layout of the toolbar
        x = tb_x + self._toolbar_pad
        y = self._toolbar_pad
        max_w = tb_w - 2 * self._toolbar_pad
        row_h = self._toolbar_row_h
        gap = self._toolbar_gap

        self.ui_rects.clear()

        # --- buttons ---
        # Speed − | Speed +
        half_w = (max_w - gap) // 2
        self.ui_rects["btn_speed_minus"] = self._draw_button(screen, x, y, half_w, row_h, "Speed −")
        self.ui_rects["btn_speed_plus"]  = self._draw_button(screen, x + half_w + gap, y, half_w, row_h, "Speed +")
        y += row_h + gap

        # Points − | Points +
        self.ui_rects["btn_points_minus"] = self._draw_button(screen, x, y, half_w, row_h, "Points −")
        self.ui_rects["btn_points_plus"]  = self._draw_button(screen, x + half_w + gap, y, half_w, row_h, "Points +")
        y += row_h + gap

        # toggle button for left paddle mode (AI/Playing)
        mode_label = f"(toggle) {self.player_mode_left}"
        self.ui_rects["btn_mode"] = self._draw_button(screen, x, y, max_w, row_h, mode_label)
        y += row_h + gap

        # inputs fields
        keys = ["epsilon", "reward_hit", "reward_goal", "reward_miss", "iterations"]

        # inner right border of the toolbar
        inner_right = tb_x + tb_w - self._toolbar_pad
        label_gap   = 8

        # determine the maximum label width
        max_lbl_w = 0
        for key in keys:
            lbl_surf = self._font.render(self.ui_inputs[key]["label"], True, (255,255,255))
            max_lbl_w = max(max_lbl_w, lbl_surf.get_width())

        # remaining field width
        fld_w = max_w - max_lbl_w - label_gap
        fld_h = row_h

        # render input fields
        for key in keys:
            field = self.ui_inputs[key]
            
            # right alignmened rect
            r_x = inner_right - fld_w
            rect = pygame.Rect(r_x, y, fld_w, fld_h)
            pygame.draw.rect(screen, (200,200,200) if field.get("active") else (120,120,120), rect, border_radius=6)

            # text of the field
            show_text = field["text"] if (field.get("active") and field.get("text") is not None) else str(field["value"])
            val_surf = self._font.render(show_text, True, (0,0,0))
            screen.blit(val_surf, (rect.x + 6, rect.y + (rect.h - val_surf.get_height()) // 2))

            # right aligned label on the left of the input field
            lbl_surf = self._font.render(field["label"], True, (255,255,255))
            lbl_x = r_x - label_gap - lbl_surf.get_width()
            lbl_y = y + (fld_h - lbl_surf.get_height()) // 2
            screen.blit(lbl_surf, (lbl_x, lbl_y))

            # save for event handling
            self.ui_rects[f"inp_{key}"] = rect
            field["rect"] = rect

            y += fld_h + gap

        # train button
        train_label = "Stop" if self.training_running else "Train"
        self.ui_rects["btn_train"] = self._draw_button(screen, x, y, max_w, row_h, train_label)
        y += row_h + gap

        # progress bar
        if isinstance(self.training_ui, dict):
            it = int(self.training_ui.get("it", 0))
            iterations = max(1, int(self.training_ui.get("iterations", 1)))
            prog = max(0.0, min(1.0, it / iterations))

            pb_x = tb_x + self._toolbar_pad
            pb_y = y + gap + 12
            pb_w = tb_w - 2 * self._toolbar_pad
            pb_h = 18

            pygame.draw.rect(screen, (50, 50, 50), (pb_x, pb_y, pb_w, pb_h), border_radius=6)
            fill_w = int(pb_w * prog)
            if fill_w > 0:
                pygame.draw.rect(screen, (0, 180, 0), (pb_x, pb_y, fill_w, pb_h), border_radius=6)

            label = f"Training: {it}/{iterations}"
            lbl_surf = self._font.render(label, True, (220, 220, 220))
            screen.blit(lbl_surf, (pb_x, pb_y - lbl_surf.get_height() - 2))

            y = pb_y + pb_h

        # middle line
        pygame.draw.line(
            screen, (200, 200, 200),
            (field_rect.centerx, 0),
            (field_rect.centerx, h),
            width=1
        )

        # score
        score_text = [f"{self.score_left}", ":", f"{self.score_right}"]
        big_font = pygame.font.SysFont(None, 80)
        x_shift = -50
        x_shift_increase = 50
        for text in score_text:
            score_surf = big_font.render(text, True, (255, 255, 255))
            screen.blit(score_surf, (field_rect.centerx - score_surf.get_width() // 2 + x_shift, 20))
            x_shift += x_shift_increase

        # points to win
        to_win_text = f"to win: {self.config['env']['points_to_win']}"
        to_win_surface = self._font.render(to_win_text, True, (200, 200, 200))
        screen.blit(to_win_surface, (20, 20))

        # current game speed
        info_text = f"speed×{self.speed_factor:.1f}"
        info_surf = self._font.render(info_text, True, (200, 200, 200))
        screen.blit(info_surf, (field_rect.right - info_surf.get_width() - 20, 20))

        # convert world coordinates to pixel coordinates
        def wx_to_px(xw):
            return int(field_rect.x + (xw + self._half_w()) / (2 * self._half_w()) * field_rect.w)
        def wy_to_py(yw):
            return int(field_rect.y + (yw + self._half_h()) / (2 * self._half_h()) * field_rect.h)

        # render ball
        bx = wx_to_px(self.bx)
        by = wy_to_py(self.by)
        pygame.draw.circle(screen, (255, 255, 255), (bx, by), 8)

        # render paddles
        paddle_pix_h = int(self.config["env"]["paddle_h"] / (2 * self._half_h()) * field_rect.h)
        paddle_pix_w = max(8, int(self.config["env"]["paddle_thickness"] / self.config["env"]["field_w"] * field_rect.w))
        pyL = wy_to_py(self.py_left)
        pyR = wy_to_py(self.py_right)
        px_r = wx_to_px(self._half_w() - self.config["env"]["paddle_thickness"])
        px_l = wx_to_px(-self._half_w() + self.config["env"]["paddle_thickness"])
        pygame.draw.rect(screen, (0, 200, 0), (px_l - paddle_pix_w, pyL - paddle_pix_h // 2, paddle_pix_w, paddle_pix_h))
        pygame.draw.rect(screen, (0, 120, 255), (px_r, pyR - paddle_pix_h // 2, paddle_pix_w, paddle_pix_h))

        # flip backbufer with frontbuffer (show what was drawn at once)
        pygame.display.flip()


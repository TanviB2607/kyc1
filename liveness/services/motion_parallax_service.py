import numpy as np
import time
from collections import deque


class MotionParallaxService:
    """
    Motion-parallax based replay detection.
    Balanced for real-user UX and strong replay rejection.
    """

    # MediaPipe FaceMesh landmark indices
    NOSE = 1
    LEFT_CHEEK = 234
    RIGHT_CHEEK = 454

    def __init__(
        self,
        window_size=12,
        min_motion=0.005,
        base_threshold=0.22,
        rigid_corr_threshold=0.92,
        initial_buffer_seconds=5.0,
        debug=False,
    ):
        self.window_size = window_size
        self.min_motion = min_motion
        self.base_threshold = base_threshold
        self.rigid_corr_threshold = rigid_corr_threshold
        self.debug = debug

        self.history = deque(maxlen=window_size)
        self.suspect_frames = 0

        self.session_start_time = time.time()
        self.INITIAL_BUFFER_SECONDS = initial_buffer_seconds

    # --------------------------------------------------

    def update(self, landmarks, current_action=None):
        """
        Returns True if SPOOF detected
        """

        # ⏳ Initial UX buffer
        if time.time() - self.session_start_time < self.INITIAL_BUFFER_SECONDS:
            self.history.append(self._extract_points(landmarks))
            return False

        # 🚫 Skip expressive-only actions
        if current_action in ("BLINK", "SMILE"):
            self.history.append(self._extract_points(landmarks))
            self.suspect_frames = 0
            return False

        self.history.append(self._extract_points(landmarks))

        if len(self.history) < self.window_size:
            return False

        score = self._parallax_score(current_action)

        if self.debug:
            print(f"[PARALLAX] action={current_action} score={score:.3f}")

        # Action-aware threshold
        if current_action in ("LEFT", "RIGHT"):
            threshold = self.base_threshold * 0.7
        elif current_action == "NOD":
            threshold = self.base_threshold
        else:
            return False

        # 🔴 HARD FAIL
        if score < threshold * 0.55:
            return True

        # 🟠 SOFT FAIL (persistent rigidity)
        if score < threshold:
            self.suspect_frames += 1
        else:
            self.suspect_frames = 0

        return self.suspect_frames >= self.window_size

    # --------------------------------------------------

    def _extract_points(self, lm):
        return {
            "nose": np.array([lm[self.NOSE].x, lm[self.NOSE].y, lm[self.NOSE].z]),
            "lcheek": np.array([lm[self.LEFT_CHEEK].x, lm[self.LEFT_CHEEK].y, lm[self.LEFT_CHEEK].z]),
            "rcheek": np.array([lm[self.RIGHT_CHEEK].x, lm[self.RIGHT_CHEEK].y, lm[self.RIGHT_CHEEK].z]),
        }

    # --------------------------------------------------

    def _parallax_score(self, action):
        """
        Higher score → real 3D face
        Lower score  → replay / planar motion
        """

        nose_moves = []
        divergence = []
        depth_asym = []
        rigid_corr = []

        total_motion = 0.0

        for i in range(1, len(self.history)):
            prev = self.history[i - 1]
            curr = self.history[i]

            dn = curr["nose"] - prev["nose"]
            dlc = curr["lcheek"] - prev["lcheek"]
            drc = curr["rcheek"] - prev["rcheek"]

            nose_xy = np.linalg.norm(dn[:2])
            cheek_xy = (np.linalg.norm(dlc[:2]) + np.linalg.norm(drc[:2])) / 2

            # Directional head motion gate
            if abs(dn[0]) > abs(dn[1]) * 0.6 or abs(dn[1]) > abs(dn[0]) * 0.6:
                total_motion += nose_xy

            if nose_xy < self.min_motion:
                continue

            nose_moves.append(nose_xy)
            divergence.append(abs(nose_xy - cheek_xy))

            # Depth asymmetry (real face ≠ symmetric)
            depth_asym.append(
                abs(
                    (curr["lcheek"][2] - curr["rcheek"][2]) -
                    (prev["lcheek"][2] - prev["rcheek"][2])
                )
            )

            # 🔥 Rigid planar motion correlation (replay killer)
            nose_vec = dn[:2]
            cheek_vec = (dlc[:2] + drc[:2]) / 2

            corr = np.dot(nose_vec, cheek_vec) / (
                np.linalg.norm(nose_vec) * np.linalg.norm(cheek_vec) + 1e-6
            )
            rigid_corr.append(corr)

        # 🚧 No real head motion yet → do not judge
        if total_motion < self.min_motion * self.window_size:
            return 1.0

        # 🚨 HARD SPOOF: rigid planar motion
        if len(rigid_corr) >= self.window_size // 2:
            mean_corr = np.mean(rigid_corr)
            if mean_corr > self.rigid_corr_threshold:
                return 0.0

        if not nose_moves:
            return 1.0

        mean_nose = np.mean(nose_moves) + 1e-6

        div_score = np.mean(divergence) / mean_nose
        depth_score = np.mean(depth_asym) / mean_nose

        # Action-aware weighting
        if action in ("LEFT", "RIGHT"):
            score = 0.8 * div_score + 0.2 * depth_score
        else:  # NOD
            score = 0.6 * div_score + 0.4 * depth_score

        return float(np.clip(score, 0.0, 1.0))

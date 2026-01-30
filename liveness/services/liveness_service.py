
import cv2
import mediapipe as mp
import numpy as np
import random
import time


class ActiveLivenessTracker:

    ACTIONS = ["LEFT", "RIGHT", "BLINK", "SMILE", "NOD"]

    def __init__(
        self,
        face_mesh,
        mirror=True,
        baseline_frames=8,
        delta=0.10,
        sustain_frames=4,
        min_gap_frames=6,
        min_valid_frames=12,
        debug=False,
    ):
        self.face_mesh = face_mesh
        self.mirror = mirror

        self.BASELINE_FRAMES = baseline_frames
        self.DELTA = delta
        self.SUSTAIN_FRAMES = sustain_frames
        self.MIN_GAP_FRAMES = min_gap_frames
        self.MIN_VALID_FRAMES = min_valid_frames
        self.debug = debug

        # RANDOM ACTION ORDER
        self.action_queue = random.sample(self.ACTIONS, len(self.ACTIONS))
        self.current_action = self.action_queue.pop(0)

        self.sustain = 0
        self.last_event_i = -99999

        self.offsets_x = []
        self.offsets_y = []

        self.baseline_x = None
        self.baseline_y = None

        self.left_thr = None
        self.right_thr = None
        self.up_thr = None
        self.down_thr = None

        self.blink_count = 0
        self.eye_closed = False
        self.ear_buffer = []

        self.smile_count = 0
        self.mouth_ratio_buffer = []

        # 🔥 IDLE CHECK
        self.ACTION_TIMEOUT = 10  # seconds
        self.action_start_time = time.time()



    # --------------------------------------------------

    @staticmethod
    def _dist(a, b):
        return float(np.hypot(a.x - b.x, a.y - b.y))

    def _eye_ear_ratio(self, lm, left=True):
        if left:
            outer, inner, upper, lower = 33, 133, 159, 145
        else:
            outer, inner, upper, lower = 263, 362, 386, 374

        horiz = self._dist(lm[outer], lm[inner])
        vert = self._dist(lm[upper], lm[lower])
        if horiz <= 1e-6:
            return None
        return vert / horiz

    def _mouth_ratio(self, lm):
        left = lm[61]
        right = lm[291]
        top = lm[13]
        bottom = lm[14]

        horiz = self._dist(left, right)
        vert = self._dist(top, bottom)

        if horiz <= 1e-6:
            return None
        return vert / horiz

    # --------------------------------------------------

    def _ensure_baseline(self):

        if self.baseline_x is None and len(self.offsets_x) >= self.BASELINE_FRAMES:
            early = [v for _, v in self.offsets_x[:self.BASELINE_FRAMES]]
            self.baseline_x = float(np.median(early))
            self.left_thr = self.baseline_x - self.DELTA
            self.right_thr = self.baseline_x + self.DELTA

        if self.baseline_y is None and len(self.offsets_y) >= self.BASELINE_FRAMES:
            early = [v for _, v in self.offsets_y[:self.BASELINE_FRAMES]]
            self.baseline_y = float(np.median(early))
            self.up_thr = self.baseline_y - self.DELTA
            self.down_thr = self.baseline_y + self.DELTA

    # --------------------------------------------------

    def _next_action(self):

        if not self.action_queue:
            self.current_action = None
            return    # action completed

        self.current_action = self.action_queue.pop(0)
        self.action_start_time = time.time()

        self.sustain = 0
        self.blink_count = 0
        self.eye_closed = False
        self.ear_buffer.clear()

        self.smile_count = 0
        self.mouth_ratio_buffer.clear()



    # --------------------------------------------------

    def update(self, frame, i):

        # ⏱ FAIL if no movement for 10 seconds
        if time.time() - self.action_start_time > self.ACTION_TIMEOUT:
            return "FAILED", {
                    "reason": "ACTION_TIMEOUT",
                    "pending_action": self.current_action
                    }

        if self.mirror:
            frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.face_mesh.process(rgb)

        if not res.multi_face_landmarks:
            return "IN_PROGRESS", {"action": self.current_action, "reason": "no_face"}

        lm = res.multi_face_landmarks[0].landmark

        # ------------------------------------
        # HEAD MOVEMENT
        left_eye = lm[33]
        right_eye = lm[263]
        nose = lm[1]

        eye_mid_x = (left_eye.x + right_eye.x) / 2
        eye_mid_y = (left_eye.y + right_eye.y) / 2
        eye_dist = abs(right_eye.x - left_eye.x)

        if eye_dist > 1e-6:
            off_x = (nose.x - eye_mid_x) / eye_dist
            off_y = (nose.y - eye_mid_y) / eye_dist

            self.offsets_x.append((i, off_x))
            self.offsets_y.append((i, off_y))

            # 👇 movement detected
            if abs(off_x) > 0.05 or abs(off_y) > 0.05:
                self.last_movement_time = time.time()

        # ------------------------------------
        # BLINK
        ear_l = self._eye_ear_ratio(lm, True)
        ear_r = self._eye_ear_ratio(lm, False)
        ear = (ear_l + ear_r) / 2 if ear_l and ear_r else None

        # ------------------------------------
        # SMILE
        mouth_ratio = self._mouth_ratio(lm)

        self._ensure_baseline()

        if self.baseline_x is None or self.baseline_y is None:
            return "IN_PROGRESS", {"action": self.current_action, "reason": "calibrating"}


        off_x = self.offsets_x[-1][1]
        off_y = self.offsets_y[-1][1]

        # --------------------------------------------------
        if self.current_action == "LEFT":
            self.sustain = self.sustain + 1 if off_x < self.left_thr else 0
            if self.sustain >= self.SUSTAIN_FRAMES:
                self._next_action()
                return "IN_PROGRESS", {"action_done": True}


        elif self.current_action == "RIGHT":
            self.sustain = self.sustain + 1 if off_x > self.right_thr else 0
            if self.sustain >= self.SUSTAIN_FRAMES:
                self._next_action()
                return "IN_PROGRESS", {"action_done": True}


        elif self.current_action == "NOD":

            nod_threshold = self.down_thr * 0.7

            self.sustain = self.sustain + 1 if off_y > nod_threshold else 0

            if self.sustain >= self.SUSTAIN_FRAMES:
                self._next_action()
                return "IN_PROGRESS", {"action_done": True}


        elif self.current_action == "BLINK" and ear:

            self.ear_buffer.append(ear)

        if len(self.ear_buffer) > 30:
            self.ear_buffer = self.ear_buffer[-30:]

        if len(self.ear_buffer) >= 10:
            base = np.percentile(self.ear_buffer, 70)
            thr = base * 0.75

            if ear < thr and not self.eye_closed:
                self.eye_closed = True

            elif ear >= thr and self.eye_closed:
                self.blink_count += 1
                self.eye_closed = False

            if self.blink_count >= 1:
                self._next_action()
                return "IN_PROGRESS", {"action_done": True}


        elif self.current_action == "SMILE" and mouth_ratio:

            self.mouth_ratio_buffer.append(mouth_ratio)
            if len(self.mouth_ratio_buffer) > 30:
                self.mouth_ratio_buffer = self.mouth_ratio_buffer[-30:]

            # wait until buffer ready
            if len(self.mouth_ratio_buffer) >= 10:

                baseline = np.mean(self.mouth_ratio_buffer[:5])

                # easier threshold
                if mouth_ratio > baseline * 1.15:
                    self.smile_count += 1

                if self.smile_count >= 3:
                    self._next_action()
                    return "IN_PROGRESS", {"action_done": True}



        # --------------------------------------------------

        if self.current_action is None:
            return "PASSED", {"status": "LIVENESS_PASSED"}

        return "IN_PROGRESS", {
            "action": self.current_action,
            "queue_left": self.action_queue
        }

    # --------------------------------------------------

    def finalize(self):
        return "FAILED", {
            "pending_action": self.current_action,
            "queue_left": self.action_queue
        }
# =========================================================

class LivenessService:
    """Loads MediaPipe once"""

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def create_tracker(self):
        return ActiveLivenessTracker(self.face_mesh)

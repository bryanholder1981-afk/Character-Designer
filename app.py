import math
import tkinter as tk
from tkinter import ttk
from typing import Dict, List, Tuple

Point = Tuple[float, float]


class ToushinApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Toushin Spline Head Mapper")
        self.root.geometry("1200x760")

        self.raw_points: List[Point] = []
        self.spline_points: List[Point] = []
        self.pose_points: Dict[str, Point] = {}
        self.segment_lengths: Dict[str, Tuple[float, float]] = {}
        self.head_size_px: float = 0.0
        self.drag_joint: str | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill=tk.X)

        ttk.Label(top, text="Ratio (Heads):").pack(side=tk.LEFT, padx=(0, 6))

        self.ratio_var = tk.StringVar(value="1:7")
        self.ratio_combo = ttk.Combobox(
            top,
            textvariable=self.ratio_var,
            state="readonly",
            width=8,
            values=["1:5", "1:5.5", "1:6", "1:6.5", "1:7", "1:7.5", "1:8"],
        )
        self.ratio_combo.pack(side=tk.LEFT)

        ttk.Button(top, text="Apply Heads", command=self.apply_heads).pack(
            side=tk.LEFT, padx=8
        )
        ttk.Button(top, text="Clear", command=self.clear_canvas).pack(side=tk.LEFT)

        self.info_var = tk.StringVar(
            value="Draw with left mouse drag. Release to smooth spline, then apply heads."
        )
        ttk.Label(top, textvariable=self.info_var).pack(side=tk.LEFT, padx=14)

        self.canvas = tk.Canvas(self.root, bg="#1e1e1e", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

    def on_press(self, event: tk.Event) -> None:
        hit_joint = self._hit_test_joint((event.x, event.y))
        if hit_joint is not None:
            self.drag_joint = hit_joint
            self.raw_points = []
            return

        self.drag_joint = None
        self.pose_points = {}
        self.segment_lengths = {}
        self.head_size_px = 0.0
        self.raw_points = [(event.x, event.y)]
        self.spline_points = []
        self.canvas.delete("all")

    def on_drag(self, event: tk.Event) -> None:
        if self.drag_joint is not None:
            self._drag_joint_to(self.drag_joint, (event.x, event.y))
            self._draw_limb_guides()
            return

        p = (event.x, event.y)
        if not self.raw_points:
            self.raw_points = [p]
            return

        prev = self.raw_points[-1]
        if self._distance(prev, p) >= 2.0:
            self.raw_points.append(p)
            self.canvas.create_line(
                prev[0], prev[1], p[0], p[1], fill="#88b4ff", width=2, tags="raw"
            )

    def on_release(self, _event: tk.Event) -> None:
        if self.drag_joint is not None:
            self.drag_joint = None
            self.info_var.set("Joint moved. Limb segment lengths preserved.")
            return

        if len(self.raw_points) < 2:
            self.info_var.set("Need at least 2 points.")
            return

        self.spline_points = self._catmull_rom_chain(self.raw_points, samples_per_seg=12)
        self._draw_spline()
        self.info_var.set(
            f"Spline ready. Length: {self._polyline_length(self.spline_points):.1f}px"
        )

    def _draw_spline(self) -> None:
        self.canvas.delete("spline")
        self.canvas.delete("heads")

        if len(self.spline_points) < 2:
            return

        flat = [coord for p in self.spline_points for coord in p]
        self.canvas.create_line(
            *flat,
            fill="#ffd166",
            width=3,
            smooth=False,
            tags="spline",
        )

    def apply_heads(self) -> None:
        if len(self.spline_points) < 2:
            self.info_var.set("Draw a spline first.")
            return

        ratio_text = self.ratio_var.get().strip()
        try:
            heads = float(ratio_text.split(":")[1])
        except (IndexError, ValueError):
            self.info_var.set("Invalid ratio value.")
            return

        total_len = self._polyline_length(self.spline_points)
        if total_len <= 1:
            self.info_var.set("Spline length too short.")
            return

        head_size = total_len / heads
        self.head_size_px = head_size
        centers = self._sample_head_centers(self.spline_points, head_size=head_size)
        left_shoulder: Point | None = None
        right_shoulder: Point | None = None
        left_hip: Point | None = None
        right_hip: Point | None = None

        self.canvas.delete("heads")

        for i, c in enumerate(centers, start=1):
            if i > 1:
                continue
            r = head_size / 2
            self.canvas.create_oval(
                c[0] - r,
                c[1] - r,
                c[0] + r,
                c[1] + r,
                outline="#06d6a0",
                width=2,
                tags="heads",
            )
            self.canvas.create_text(
                c[0],
                c[1],
                text=str(i),
                fill="#ffffff",
                font=("Segoe UI", 9, "bold"),
                tags="heads",
            )

        # Shoulder-start guides: two 0.5-head circles.
        # Their centers align with the head-2 midline point (1.5 heads from start).
        if len(centers) >= 2:
            head2_midline = self._point_at_distance(self.spline_points, head_size * 1.5)
            if head2_midline is not None:
                shoulder_r = head_size * 0.25  # diameter = 0.5 * head_size
                shoulder_offset = head_size * 0.75
                shoulder_drop = head_size * 0.25
                shoulder_shift_up = head_size * 0.5
                tangent = self._tangent_at_distance(
                    self.spline_points,
                    head_size * 1.5,
                    delta=max(2.0, head_size * 0.1),
                )
                if tangent is None:
                    tangent = (1.0, 0.0)

                nx, ny = -tangent[1], tangent[0]
                left_top = (
                    head2_midline[0] - (nx * shoulder_offset),
                    head2_midline[1] - (ny * shoulder_offset) + shoulder_drop - shoulder_shift_up,
                )
                right_top = (
                    head2_midline[0] + (nx * shoulder_offset),
                    head2_midline[1] + (ny * shoulder_offset) + shoulder_drop - shoulder_shift_up,
                )
                shoulder_centers = [
                    (left_top[0], left_top[1] + shoulder_r),
                    (right_top[0], right_top[1] + shoulder_r),
                ]
                left_shoulder, right_shoulder = shoulder_centers
                self.pose_points["left_shoulder"] = left_shoulder
                self.pose_points["right_shoulder"] = right_shoulder

                for sx, sy in shoulder_centers:
                    self.canvas.create_oval(
                        sx - shoulder_r,
                        sy - shoulder_r,
                        sx + shoulder_r,
                        sy + shoulder_r,
                        outline="#ef476f",
                        width=2,
                        tags="heads",
                    )

        # Arm guide: from shoulders, elbows at 3/4 and hands at 4/5 intersections.
        if left_shoulder is not None and right_shoulder is not None and total_len >= head_size * 4.0:
            elbow_midline = self._point_at_distance(self.spline_points, head_size * 3.0)
            hand_midline = self._point_at_distance(self.spline_points, head_size * 4.0)
            if elbow_midline is not None and hand_midline is not None:
                left_elbow = (left_shoulder[0], elbow_midline[1])
                right_elbow = (right_shoulder[0], elbow_midline[1])
                left_hand = (left_shoulder[0], hand_midline[1])
                right_hand = (right_shoulder[0], hand_midline[1])
                # Forearm = 5/6 of upper arm; reposition hands along elbow direction.
                upper_arm_left = self._distance(left_shoulder, left_elbow)
                upper_arm_right = self._distance(right_shoulder, right_elbow)
                forearm_left = upper_arm_left * (5.0 / 6.0)
                forearm_right = upper_arm_right * (5.0 / 6.0)
                left_hand = (
                    left_elbow[0] + self._unit_vector((left_hand[0] - left_elbow[0], left_hand[1] - left_elbow[1]))[0] * forearm_left,
                    left_elbow[1] + self._unit_vector((left_hand[0] - left_elbow[0], left_hand[1] - left_elbow[1]))[1] * forearm_left,
                )
                right_hand = (
                    right_elbow[0] + self._unit_vector((right_hand[0] - right_elbow[0], right_hand[1] - right_elbow[1]))[0] * forearm_right,
                    right_elbow[1] + self._unit_vector((right_hand[0] - right_elbow[0], right_hand[1] - right_elbow[1]))[1] * forearm_right,
                )
                self.pose_points["left_elbow"] = left_elbow
                self.pose_points["right_elbow"] = right_elbow
                self.pose_points["left_hand"] = left_hand
                self.pose_points["right_hand"] = right_hand
                self.segment_lengths["arm_left"] = (upper_arm_left, forearm_left)
                self.segment_lengths["arm_right"] = (upper_arm_right, forearm_right)

        # Hip guide: peak width is 1.25 heads at the centerline of head 4.
        if total_len >= head_size * 3.5:
            hip_peak = self._point_at_distance(self.spline_points, head_size * 3.5)
            if hip_peak is not None:
                tangent = self._tangent_at_distance(
                    self.spline_points,
                    head_size * 3.5,
                    delta=max(2.0, head_size * 0.1),
                )
                if tangent is None:
                    tangent = (1.0, 0.0)

                nx, ny = -tangent[1], tangent[0]
                half_hip_width = head_size * 0.625  # full width = 1.25 * head_size
                left_hip = (
                    hip_peak[0] - (nx * half_hip_width),
                    hip_peak[1] - (ny * half_hip_width),
                )
                right_hip = (
                    hip_peak[0] + (nx * half_hip_width),
                    hip_peak[1] + (ny * half_hip_width),
                )
                self.pose_points["left_hip"] = left_hip
                self.pose_points["right_hip"] = right_hip

                self.canvas.create_line(
                    left_hip[0],
                    left_hip[1],
                    right_hip[0],
                    right_hip[1],
                    fill="#118ab2",
                    width=3,
                    tags="heads",
                )

                hip_node_r = max(2.0, head_size * 0.06)
                for hx, hy in (left_hip, right_hip):
                    self.canvas.create_oval(
                        hx - hip_node_r,
                        hy - hip_node_r,
                        hx + hip_node_r,
                        hy + hip_node_r,
                        outline="#118ab2",
                        width=2,
                        tags="heads",
                    )

        # Waist guide: peak width is 0.75 heads at the centerline of head 3.
        if total_len >= head_size * 2.5:
            waist_peak = self._point_at_distance(self.spline_points, head_size * 2.5)
            if waist_peak is not None:
                tangent = self._tangent_at_distance(
                    self.spline_points,
                    head_size * 2.5,
                    delta=max(2.0, head_size * 0.1),
                )
                if tangent is None:
                    tangent = (1.0, 0.0)

                nx, ny = -tangent[1], tangent[0]
                half_waist_width = head_size * 0.375  # full width = 0.75 * head_size
                left_waist = (
                    waist_peak[0] - (nx * half_waist_width),
                    waist_peak[1] - (ny * half_waist_width),
                )
                right_waist = (
                    waist_peak[0] + (nx * half_waist_width),
                    waist_peak[1] + (ny * half_waist_width),
                )

                self.pose_points["left_waist"] = left_waist
                self.pose_points["right_waist"] = right_waist

                self.canvas.create_line(
                    left_waist[0],
                    left_waist[1],
                    right_waist[0],
                    right_waist[1],
                    fill="#f78c6b",
                    width=3,
                    tags="heads",
                )

                waist_node_r = max(2.0, head_size * 0.05)
                for wx, wy in (left_waist, right_waist):
                    self.canvas.create_oval(
                        wx - waist_node_r,
                        wy - waist_node_r,
                        wx + waist_node_r,
                        wy + waist_node_r,
                        outline="#f78c6b",
                        width=2,
                        tags="heads",
                    )

        # Leg guide: keep hip X positions, with knees at 5/6 and feet at head-7 midline.
        if left_hip is not None and right_hip is not None and total_len >= head_size * 6.5:
            knee_midline = self._point_at_distance(self.spline_points, head_size * 5.0)
            foot_midline = self._point_at_distance(self.spline_points, head_size * 6.5)
            if knee_midline is not None and foot_midline is not None:
                left_knee = (left_hip[0], knee_midline[1])
                right_knee = (right_hip[0], knee_midline[1])
                left_foot = (left_hip[0], foot_midline[1])
                right_foot = (right_hip[0], foot_midline[1])
                self.pose_points["left_knee"] = left_knee
                self.pose_points["right_knee"] = right_knee
                self.pose_points["left_foot"] = left_foot
                self.pose_points["right_foot"] = right_foot
                self.segment_lengths["leg_left"] = (
                    self._distance(left_hip, left_knee),
                    self._distance(left_knee, left_foot),
                )
                self.segment_lengths["leg_right"] = (
                    self._distance(right_hip, right_knee),
                    self._distance(right_knee, right_foot),
                )

        self._draw_limb_guides()

        self.info_var.set(
            f"Applied ratio {ratio_text}. Head size ≈ {head_size:.1f}px, placed {len(centers)} heads + shoulder, waist, hip, arm, and leg guides."
        )

    def clear_canvas(self) -> None:
        self.raw_points = []
        self.spline_points = []
        self.pose_points = {}
        self.segment_lengths = {}
        self.head_size_px = 0.0
        self.drag_joint = None
        self.canvas.delete("all")
        self.info_var.set("Canvas cleared.")

    def _draw_limb_guides(self) -> None:
        self.canvas.delete("limbs")
        self.canvas.delete("stick")

        required_arm = {
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_hand",
            "right_hand",
        }
        if required_arm.issubset(self.pose_points.keys()):
            upper_arm_width = self.head_size_px * 0.25
            wrist_width = self.head_size_px * 0.2
            for side, shoulder_pt, elbow_pt, hand_pt in (
                (
                    "left",
                    self.pose_points["left_shoulder"],
                    self.pose_points["left_elbow"],
                    self.pose_points["left_hand"],
                ),
                (
                    "right",
                    self.pose_points["right_shoulder"],
                    self.pose_points["right_elbow"],
                    self.pose_points["right_hand"],
                ),
            ):
                opposite_shoulder = (
                    self.pose_points["right_shoulder"]
                    if side == "left"
                    else self.pose_points["left_shoulder"]
                )
                opposite_elbow = (
                    self.pose_points["right_elbow"]
                    if side == "left"
                    else self.pose_points["left_elbow"]
                )
                opposite_hand = (
                    self.pose_points["right_hand"]
                    if side == "left"
                    else self.pose_points["left_hand"]
                )

                shoulder_in_dir = self._unit_vector(
                    (
                        opposite_shoulder[0] - shoulder_pt[0],
                        opposite_shoulder[1] - shoulder_pt[1],
                    )
                )
                elbow_in_dir = self._unit_vector(
                    (opposite_elbow[0] - elbow_pt[0], opposite_elbow[1] - elbow_pt[1])
                )
                hand_in_dir = self._unit_vector(
                    (opposite_hand[0] - hand_pt[0], opposite_hand[1] - hand_pt[1])
                )

                shoulder_inset = upper_arm_width * 0.5
                elbow_inset = upper_arm_width * 0.5
                hand_inset = wrist_width * 0.5

                inner_shoulder_pt = (
                    shoulder_pt[0] + shoulder_in_dir[0] * shoulder_inset,
                    shoulder_pt[1] + shoulder_in_dir[1] * shoulder_inset,
                )
                inner_elbow_pt = (
                    elbow_pt[0] + elbow_in_dir[0] * elbow_inset,
                    elbow_pt[1] + elbow_in_dir[1] * elbow_inset,
                )
                inner_hand_pt = (
                    hand_pt[0] + hand_in_dir[0] * hand_inset,
                    hand_pt[1] + hand_in_dir[1] * hand_inset,
                )

                self._draw_tapered_limb(
                    [inner_shoulder_pt, inner_elbow_pt],
                    start_width=upper_arm_width,
                    end_width=upper_arm_width,
                    fill="#cdb4db",
                    outline="#cdb4db",
                    tags="limbs",
                )
                self._draw_tapered_limb(
                    [inner_elbow_pt, inner_hand_pt],
                    start_width=upper_arm_width,
                    end_width=wrist_width,
                    fill="#cdb4db",
                    outline="#cdb4db",
                    tags="limbs",
                )

            arm_joint_r = max(3.0, self.head_size_px * 0.05)
            for key in ("left_elbow", "right_elbow", "left_hand", "right_hand"):
                x, y = self.pose_points[key]
                self.canvas.create_oval(
                    x - arm_joint_r,
                    y - arm_joint_r,
                    x + arm_joint_r,
                    y + arm_joint_r,
                    outline="#cdb4db",
                    width=2,
                    tags="limbs",
                )

        required_leg = {
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_foot",
            "right_foot",
        }
        if required_leg.issubset(self.pose_points.keys()):
            thigh_start_width = self.head_size_px * 0.6
            knee_width = self.head_size_px * 0.45
            calf_end_width = self.head_size_px * 0.35
            for side, hip_pt, knee_pt, foot_pt in (
                (
                    "left",
                    self.pose_points["left_hip"],
                    self.pose_points["left_knee"],
                    self.pose_points["left_foot"],
                ),
                (
                    "right",
                    self.pose_points["right_hip"],
                    self.pose_points["right_knee"],
                    self.pose_points["right_foot"],
                ),
            ):
                opposite_hip = (
                    self.pose_points["right_hip"]
                    if side == "left"
                    else self.pose_points["left_hip"]
                )
                opposite_knee = (
                    self.pose_points["right_knee"]
                    if side == "left"
                    else self.pose_points["left_knee"]
                )
                opposite_foot = (
                    self.pose_points["right_foot"]
                    if side == "left"
                    else self.pose_points["left_foot"]
                )
                in_dir = self._unit_vector(
                    (opposite_hip[0] - hip_pt[0], opposite_hip[1] - hip_pt[1])
                )
                knee_in_dir = self._unit_vector(
                    (opposite_knee[0] - knee_pt[0], opposite_knee[1] - knee_pt[1])
                )
                foot_in_dir = self._unit_vector(
                    (opposite_foot[0] - foot_pt[0], opposite_foot[1] - foot_pt[1])
                )
                inset = thigh_start_width * 0.5
                knee_inset = knee_width * 0.5
                foot_inset = calf_end_width * 0.5
                inner_hip_pt = (
                    hip_pt[0] + in_dir[0] * inset,
                    hip_pt[1] + in_dir[1] * inset,
                )
                inner_knee_pt = (
                    knee_pt[0] + knee_in_dir[0] * knee_inset,
                    knee_pt[1] + knee_in_dir[1] * knee_inset,
                )
                inner_foot_pt = (
                    foot_pt[0] + foot_in_dir[0] * foot_inset,
                    foot_pt[1] + foot_in_dir[1] * foot_inset,
                )
                self._draw_tapered_limb(
                    [inner_hip_pt, inner_knee_pt],
                    start_width=thigh_start_width,
                    end_width=knee_width,
                    fill="#8ecae6",
                    outline="#8ecae6",
                    tags="limbs",
                )
                self._draw_tapered_limb(
                    [inner_knee_pt, inner_foot_pt],
                    start_width=knee_width,
                    end_width=calf_end_width,
                    fill="#8ecae6",
                    outline="#8ecae6",
                    tags="limbs",
                )

            leg_joint_r = max(3.0, self.head_size_px * 0.05)
            for key in ("left_knee", "right_knee", "left_foot", "right_foot"):
                x, y = self.pose_points[key]
                self.canvas.create_oval(
                    x - leg_joint_r,
                    y - leg_joint_r,
                    x + leg_joint_r,
                    y + leg_joint_r,
                    outline="#8ecae6",
                    width=2,
                    tags="limbs",
                )

        self._draw_derived_stick_figure()

        # Body-side curves: shoulder -> waist -> hip on each side.
        # Catmull-Rom is used so the curve passes exactly through every point.
        required_body = {"left_shoulder", "right_shoulder", "left_waist", "right_waist", "left_hip", "right_hip"}
        if required_body.issubset(self.pose_points.keys()):
            for side in ("left", "right"):
                s = self.pose_points[f"{side}_shoulder"]
                w = self.pose_points[f"{side}_waist"]
                h = self.pose_points[f"{side}_hip"]
                curve = self._catmull_rom_chain([s, w, h], samples_per_seg=24)
                flat = [coord for pt in curve for coord in pt]
                if len(flat) >= 4:
                    self.canvas.create_line(
                        *flat,
                        fill="#ffffff",
                        width=2,
                        smooth=False,
                        tags="limbs",
                    )

    def _draw_derived_stick_figure(self) -> None:
        required = {
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_hand",
            "right_hand",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_foot",
            "right_foot",
        }
        if not required.issubset(self.pose_points.keys()):
            return

        left_shoulder = self.pose_points["left_shoulder"]
        right_shoulder = self.pose_points["right_shoulder"]
        left_elbow = self.pose_points["left_elbow"]
        right_elbow = self.pose_points["right_elbow"]
        left_hand = self.pose_points["left_hand"]
        right_hand = self.pose_points["right_hand"]
        left_hip = self.pose_points["left_hip"]
        right_hip = self.pose_points["right_hip"]
        left_knee = self.pose_points["left_knee"]
        right_knee = self.pose_points["right_knee"]
        left_foot = self.pose_points["left_foot"]
        right_foot = self.pose_points["right_foot"]

        neck = (
            (left_shoulder[0] + right_shoulder[0]) * 0.5,
            (left_shoulder[1] + right_shoulder[1]) * 0.5,
        )
        pelvis = (
            (left_hip[0] + right_hip[0]) * 0.5,
            (left_hip[1] + right_hip[1]) * 0.5,
        )

        torso_len = self._distance(neck, pelvis)
        spine_dir = self._unit_vector((neck[0] - pelvis[0], neck[1] - pelvis[1]))
        head_radius = self.head_size_px * 0.5 if self.head_size_px > 1 else max(14.0, torso_len * 0.32)
        head_center = (
            neck[0] + spine_dir[0] * (head_radius * 1.35),
            neck[1] + spine_dir[1] * (head_radius * 1.35),
        )

        stick_color = "#f1faee"
        self.canvas.create_line(
            head_center[0],
            head_center[1] + head_radius,
            neck[0],
            neck[1],
            fill=stick_color,
            width=2,
            tags="stick",
        )
        self.canvas.create_line(
            neck[0],
            neck[1],
            pelvis[0],
            pelvis[1],
            fill=stick_color,
            width=2,
            tags="stick",
        )

        for a, b in (
            (left_shoulder, left_elbow),
            (left_elbow, left_hand),
            (right_shoulder, right_elbow),
            (right_elbow, right_hand),
            (left_hip, left_knee),
            (left_knee, left_foot),
            (right_hip, right_knee),
            (right_knee, right_foot),
        ):
            self.canvas.create_line(
                a[0],
                a[1],
                b[0],
                b[1],
                fill=stick_color,
                width=2,
                tags="stick",
            )

        self.canvas.create_oval(
            head_center[0] - head_radius,
            head_center[1] - head_radius,
            head_center[0] + head_radius,
            head_center[1] + head_radius,
            outline=stick_color,
            width=2,
            tags="stick",
        )

    def _hit_test_joint(self, p: Point) -> str | None:
        if not self.pose_points:
            return None

        movable = (
            "left_elbow",
            "right_elbow",
            "left_hand",
            "right_hand",
            "left_knee",
            "right_knee",
            "left_foot",
            "right_foot",
        )
        hit_radius = max(10.0, self.head_size_px * 0.08)
        for key in movable:
            joint = self.pose_points.get(key)
            if joint is not None and self._distance(joint, p) <= hit_radius:
                return key
        return None

    def _drag_joint_to(self, joint_key: str, target: Point) -> None:
        if joint_key in ("left_hand", "right_hand"):
            side = "left" if joint_key.startswith("left") else "right"
            root = self.pose_points.get(f"{side}_shoulder")
            elbow = self.pose_points.get(f"{side}_elbow")
            if root is None or elbow is None:
                return
            l1, l2 = self.segment_lengths.get(f"arm_{side}", (0.0, 0.0))
            if l1 <= 0 or l2 <= 0:
                return
            new_elbow, new_hand = self._solve_two_bone(root, target, l1, l2, elbow)
            self.pose_points[f"{side}_elbow"] = new_elbow
            self.pose_points[f"{side}_hand"] = new_hand
            return

        if joint_key in ("left_foot", "right_foot"):
            side = "left" if joint_key.startswith("left") else "right"
            root = self.pose_points.get(f"{side}_hip")
            knee = self.pose_points.get(f"{side}_knee")
            if root is None or knee is None:
                return
            l1, l2 = self.segment_lengths.get(f"leg_{side}", (0.0, 0.0))
            if l1 <= 0 or l2 <= 0:
                return
            new_knee, new_foot = self._solve_two_bone(root, target, l1, l2, knee)
            self.pose_points[f"{side}_knee"] = new_knee
            self.pose_points[f"{side}_foot"] = new_foot
            return

        if joint_key in ("left_elbow", "right_elbow"):
            side = "left" if joint_key.startswith("left") else "right"
            root = self.pose_points.get(f"{side}_shoulder")
            old_joint = self.pose_points.get(f"{side}_elbow")
            old_end = self.pose_points.get(f"{side}_hand")
            if root is None or old_joint is None or old_end is None:
                return
            l1, l2 = self.segment_lengths.get(f"arm_{side}", (0.0, 0.0))
            if l1 <= 0 or l2 <= 0:
                return
            new_joint = self._point_at_fixed_distance(root, target, l1)
            dir_to_end = self._unit_vector((old_end[0] - old_joint[0], old_end[1] - old_joint[1]))
            new_end = (new_joint[0] + dir_to_end[0] * l2, new_joint[1] + dir_to_end[1] * l2)
            self.pose_points[f"{side}_elbow"] = new_joint
            self.pose_points[f"{side}_hand"] = new_end
            return

        if joint_key in ("left_knee", "right_knee"):
            side = "left" if joint_key.startswith("left") else "right"
            root = self.pose_points.get(f"{side}_hip")
            old_joint = self.pose_points.get(f"{side}_knee")
            old_end = self.pose_points.get(f"{side}_foot")
            if root is None or old_joint is None or old_end is None:
                return
            l1, l2 = self.segment_lengths.get(f"leg_{side}", (0.0, 0.0))
            if l1 <= 0 or l2 <= 0:
                return
            new_joint = self._point_at_fixed_distance(root, target, l1)
            dir_to_end = self._unit_vector((old_end[0] - old_joint[0], old_end[1] - old_joint[1]))
            new_end = (new_joint[0] + dir_to_end[0] * l2, new_joint[1] + dir_to_end[1] * l2)
            self.pose_points[f"{side}_knee"] = new_joint
            self.pose_points[f"{side}_foot"] = new_end

    def _point_at_fixed_distance(self, origin: Point, target: Point, distance: float) -> Point:
        ux, uy = self._unit_vector((target[0] - origin[0], target[1] - origin[1]))
        return (origin[0] + ux * distance, origin[1] + uy * distance)

    def _draw_tapered_limb(
        self,
        centerline: List[Point],
        start_width: float,
        end_width: float,
        fill: str,
        outline: str,
        tags: str,
    ) -> None:
        if len(centerline) < 2:
            return

        widths: List[float] = []
        count = len(centerline)
        for i in range(count):
            t = i / (count - 1) if count > 1 else 0.0
            widths.append(start_width + (end_width - start_width) * t)

        left_edge: List[Point] = []
        right_edge: List[Point] = []
        for i, p in enumerate(centerline):
            prev_p = centerline[i - 1] if i > 0 else centerline[i]
            next_p = centerline[i + 1] if i < count - 1 else centerline[i]
            tx, ty = self._unit_vector((next_p[0] - prev_p[0], next_p[1] - prev_p[1]))
            nx, ny = -ty, tx
            half_w = widths[i] * 0.5
            left_edge.append((p[0] + nx * half_w, p[1] + ny * half_w))
            right_edge.append((p[0] - nx * half_w, p[1] - ny * half_w))

        polygon = left_edge + list(reversed(right_edge))
        if len(polygon) < 3:
            return

        flat = [coord for pt in polygon for coord in pt]
        self.canvas.create_polygon(
            *flat,
            fill=fill,
            outline=outline,
            width=1,
            smooth=True,
            splinesteps=24,
            tags=tags,
        )

    def _unit_vector(self, v: Point) -> Point:
        mag = math.hypot(v[0], v[1])
        if mag == 0:
            return (0.0, 1.0)
        return (v[0] / mag, v[1] / mag)

    def _solve_two_bone(
        self,
        root: Point,
        target: Point,
        l1: float,
        l2: float,
        prev_joint: Point,
    ) -> Tuple[Point, Point]:
        root_to_target = (target[0] - root[0], target[1] - root[1])
        ux, uy = self._unit_vector(root_to_target)
        d = math.hypot(root_to_target[0], root_to_target[1])
        max_reach = l1 + l2
        min_reach = abs(l1 - l2)
        d_clamped = min(max(d, min_reach), max_reach)
        end = (root[0] + ux * d_clamped, root[1] + uy * d_clamped)

        if d_clamped == 0:
            return (root, end)

        a = (l1 * l1 - l2 * l2 + d_clamped * d_clamped) / (2.0 * d_clamped)
        h_sq = max(l1 * l1 - a * a, 0.0)
        h = math.sqrt(h_sq)
        p2 = (root[0] + ux * a, root[1] + uy * a)
        perp = (-uy, ux)

        j1 = (p2[0] + perp[0] * h, p2[1] + perp[1] * h)
        j2 = (p2[0] - perp[0] * h, p2[1] - perp[1] * h)
        joint = j1 if self._distance(j1, prev_joint) <= self._distance(j2, prev_joint) else j2
        return (joint, end)

    def _sample_head_centers(self, pts: List[Point], head_size: float) -> List[Point]:
        if len(pts) < 2:
            return []

        total_len = self._polyline_length(pts)
        if total_len <= 0 or head_size <= 0:
            return []

        sampled: List[Point] = []
        target = head_size * 0.5
        max_target = total_len - (head_size * 0.5)
        traversed = 0.0

        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            seg_len = self._distance(a, b)
            if seg_len == 0:
                continue

            while target <= max_target + 1e-9 and traversed + seg_len >= target:
                t = (target - traversed) / seg_len
                x = a[0] + (b[0] - a[0]) * t
                y = a[1] + (b[1] - a[1]) * t
                sampled.append((x, y))
                target += head_size

            traversed += seg_len

        return sampled

    def _catmull_rom_chain(self, pts: List[Point], samples_per_seg: int = 10) -> List[Point]:
        if len(pts) < 2:
            return pts.copy()
        if len(pts) == 2:
            return [pts[0], pts[1]]

        out: List[Point] = []

        extended = [pts[0]] + pts + [pts[-1]]

        for i in range(len(extended) - 3):
            p0, p1, p2, p3 = extended[i], extended[i + 1], extended[i + 2], extended[i + 3]
            segment = self._catmull_rom_segment(p0, p1, p2, p3, samples_per_seg)
            if out and segment:
                out.extend(segment[1:])
            else:
                out.extend(segment)

        return out

    def _point_at_distance(self, pts: List[Point], distance: float) -> Point | None:
        if len(pts) < 2:
            return None
        if distance <= 0:
            return pts[0]

        traversed = 0.0
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            seg_len = self._distance(a, b)
            if seg_len == 0:
                continue
            if traversed + seg_len >= distance:
                t = (distance - traversed) / seg_len
                x = a[0] + (b[0] - a[0]) * t
                y = a[1] + (b[1] - a[1]) * t
                return (x, y)
            traversed += seg_len

        return pts[-1]

    def _tangent_at_distance(
        self, pts: List[Point], distance: float, delta: float = 4.0
    ) -> Point | None:
        if len(pts) < 2:
            return None

        total_len = self._polyline_length(pts)
        if total_len <= 0:
            return None

        d0 = max(0.0, distance - delta)
        d1 = min(total_len, distance + delta)
        if d1 <= d0:
            return None

        p0 = self._point_at_distance(pts, d0)
        p1 = self._point_at_distance(pts, d1)
        if p0 is None or p1 is None:
            return None

        vx = p1[0] - p0[0]
        vy = p1[1] - p0[1]
        mag = math.hypot(vx, vy)
        if mag == 0:
            return None

        return (vx / mag, vy / mag)

    def _catmull_rom_segment(
        self, p0: Point, p1: Point, p2: Point, p3: Point, n: int
    ) -> List[Point]:
        points: List[Point] = []

        for i in range(n + 1):
            t = i / n
            t2 = t * t
            t3 = t2 * t

            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            points.append((x, y))

        return points

    @staticmethod
    def _distance(a: Point, b: Point) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _polyline_length(self, pts: List[Point]) -> float:
        return sum(self._distance(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def main() -> None:
    root = tk.Tk()
    try:
        root.call("tk", "scaling", 1.3)
    except tk.TclError:
        pass

    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    app = ToushinApp(root)
    _ = app
    root.mainloop()


if __name__ == "__main__":
    main()

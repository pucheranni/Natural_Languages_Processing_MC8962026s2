"""
manim_demo_scenes.py — Cena real em Manim (3Blue1Brown) para comparação lado a lado com o SVG interativo.
Não requer LaTeX (usa Text/NumberPlane/Dot/Circle nativos do Manim + ffmpeg).
Cena: EmbeddingWorldMorph — mostra 12 casos clínicos espremidos no cone anisotrópico do DistilBERT (0.046)
se separando suavemente em 3 clusters (Pancreatite, Endocardite, Tuberculose) no PubMedBERT (0.539 — 11,7x maior).
"""

from manim import (
    BLUE_C,
    DOWN,
    GREEN_C,
    GREY_B,
    LEFT,
    RED_C,
    RIGHT,
    UP,
    WHITE,
    Circle,
    Create,
    DashedVMobject,
    Dot,
    FadeIn,
    FadeOut,
    NumberPlane,
    Scene,
    Text,
    Transform,
    VGroup,
    config,
)

config.background_color = "#0B1120"


class EmbeddingWorldMorph(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-5, 5, 1],
            y_range=[-3, 3, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.4},
            axis_config={"stroke_color": "#475569", "stroke_width": 2},
        )
        title = Text("Mapa de Significado (Embeddings) — 3b1b Manim Real", font_size=26, color=WHITE).to_edge(UP, buff=0.25)
        subtitle_1 = Text("Antes: DistilBERT Genérico (Spread 0.046 — tudo amontoado)", font_size=20, color="#FCA5A5").next_to(title, DOWN, buff=0.14)

        self.play(Create(plane, run_time=1.0), FadeIn(title), FadeIn(subtitle_1))

        # 12 clinical cases starting squashed in anisotropic upper-right cone
        start_coords = [
            (2.2, 1.3), (2.6, 1.1), (2.0, 0.9), (2.4, 0.7),   # Pancreatite
            (2.8, 1.4), (3.0, 1.0), (2.3, 1.2), (2.7, 0.8),   # Endocardite
            (2.1, 1.1), (2.5, 1.4), (2.9, 0.9), (2.2, 0.6),   # Tuberculose
        ]
        target_coords = [
            (-3.2, 1.1), (-2.5, 1.3), (-3.0, 0.5), (-2.4, 0.6),   # Pancreatite (Red)
            (2.5, 1.1), (3.2, 1.2), (2.6, 0.4), (3.3, 0.5),       # Endocardite (Blue)
            (-0.4, -1.3), (0.4, -1.2), (-0.3, -1.9), (0.5, -1.8), # Tuberculose (Green)
        ]
        colors = [RED_C] * 4 + [BLUE_C] * 4 + [GREEN_C] * 4

        dots = VGroup(*[
            Dot(point=plane.c2p(x, y), radius=0.13, color=c, stroke_width=2, stroke_color=WHITE)
            for (x, y), c in zip(start_coords, colors)
        ])
        self.play(FadeIn(dots, lag_ratio=0.06, run_time=0.9))
        self.wait(0.8)

        # Morph into PubMedBERT separated clusters
        subtitle_2 = Text("Depois: PubMedBERT Biomédico (Spread 0.539 — 11,7× maior!)", font_size=20, color="#6EE7B7").next_to(title, DOWN, buff=0.14)
        target_dots = VGroup(*[
            Dot(point=plane.c2p(x, y), radius=0.13, color=c, stroke_width=2, stroke_color=WHITE)
            for (x, y), c in zip(target_coords, colors)
        ])

        halos = VGroup(
            DashedVMobject(Circle(radius=1.1, color=RED_C, stroke_width=2.4).move_to(plane.c2p(-2.8, 0.88)), num_dashes=18),
            DashedVMobject(Circle(radius=1.1, color=BLUE_C, stroke_width=2.4).move_to(plane.c2p(2.9, 0.8)), num_dashes=18),
            DashedVMobject(Circle(radius=1.1, color=GREEN_C, stroke_width=2.4).move_to(plane.c2p(0.05, -1.55)), num_dashes=18),
        )
        labels = VGroup(
            Text("Pancreatite", font_size=20, color=RED_C, weight="BOLD").next_to(halos[0], UP, buff=0.12),
            Text("Endocardite", font_size=20, color=BLUE_C, weight="BOLD").next_to(halos[1], UP, buff=0.12),
            Text("Tuberculose", font_size=20, color=GREEN_C, weight="BOLD").next_to(halos[2], DOWN, buff=0.12),
        )

        self.play(
            Transform(subtitle_1, subtitle_2),
            Transform(dots, target_dots, run_time=1.8),
        )
        self.play(Create(halos, run_time=0.9), FadeIn(labels, run_time=0.6))
        self.wait(1.6)

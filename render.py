import numpy as np
import pygame

import config


class Renderer:

	def __init__(self, mode: str):
		self.mode = mode
		pygame.init()
		pygame.display.init()
		pygame.font.init()
		w, h = config.WINDOW_SIZE
		if mode == "human":
			self.screen = pygame.display.set_mode((w, h))
			pygame.display.set_caption("FlyRacer")
		else:
			self.screen = pygame.Surface((w, h))
		self.clock = pygame.time.Clock()
		self.font = pygame.font.SysFont("monospace", 18)
		self._track_id = None
		self._bg = None
		self.scale = 1.0
		self.offset = np.zeros(2)

	def _fit(self, track):
		pts = np.vstack([track.left, track.right])
		lo, hi = pts.min(axis=0), pts.max(axis=0)
		w, h = config.WINDOW_SIZE
		margin = 40
		self.scale = min((w - 2 * margin) / (hi[0] - lo[0]), (h - 2 * margin) / hi[1] - lo[1])
		self.offset = np.array([w / 2, h / 2]) - (lo + hi) / 2 * self.scale

	def _to_screen(self, p):
		return (np.asarray(p) * self.scale + self.offset).tolist()

	def _build_background(self, track):
		"""Pre-render the static road once per track."""
		self._fit(track)
		surf = pygame.Surface(config.WINDOW_SIZE)
		surf.fill(config.COLOR_BG)
		L, R = track.left, track.right
		n = track.n
		for i in range(n):
			j = (i + 1) % n
			quad = [self._to_screen(L[i]), self._to_screen(L[j]), self._to_screen(R[j]), self._to_screen(R[i])]
			pygame.draw.polygon(surf, config.COLOR_ROAD, quad)
			pygame.draw.polygon(surf, config.COLOR_ROAD, quad, 1)

		for edge in (L, R):
			pygame.draw.lines(surf, config.COLOR_EDGE, True, [self._to_screen(p) for p in edge], 2)
		pygame.draw.line(surf, config.COLOR_START, self._to_screen(L[0]), self._to_screen(R[0]), 4)
		self._bg = surf
		self.track_id = id(track)

	def draw(self, track, pos, heading, ray_dist, hud: dict):
		if self._track_id != id(track):
			self._build_background(track)
		if self.mode == "human":
			pygame.event.pump()
		self.screen.blit(self._bg, (0, 0))

		# Rays
		for ang, d in zip(config.RAY_ANGLES_RAD, ray_dist):
			end = pos + d * np.array([np.cos(heading + ang), np.sin(heading + ang)])
			pygame.draw.line(self.screen, config.COLOR_RAY, self._to_screen(pos), self._to_screen(end), 1)
			pygame.draw.circle(self.screen, config.COLOR_RAY, self._to_screen(end), 3)

		# Car
		fwd = np.array([np.cos(heading), np.sin(heading)])
		side = np.array([-fwd[1], fwd[0]])
		hl, hw = config.CAR_LENGTH / 2, config.CAR_WIDTH / 2
		corners = [pos + fwd * hl + side * hw, pos + fwd * hl - side * hw,
				   pos - fwd * hl - side * hw, pos - fwd * hl + side * hw]
		pygame.draw.polygon(self.screen, config.COLOR_CAR, [self._to_screen(c) for c in corners])
		pygame.draw.circle(self.screen, (255, 255, 255), self._to_screen(pos + fwd * hl), 3)

		# HUD
		text = " ".join(f"{k}: {v}" for k, v in hud.items())
		self.screen.blit(self.font.render(text, True, config.COLOR_TEXT), (0, 0))

		if self.mode == "human":
			pygame.display.flip()
			self.clock.tick(config.FPS)
			return None
		return np.transpose(pygame.surfarray.array3d(self.screen), (1, 0, 2))

	def close(self):
		pygame.display.quit()
		pygame.quit()
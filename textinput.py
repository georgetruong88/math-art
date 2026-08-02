"""Minimal single-line text entry box for typing custom equations."""

import pygame


class TextInput:
    def __init__(self, label, initial="", font=None):
        self.label = label
        self.text = initial
        self.cursor = len(initial)
        self.font = font or pygame.font.SysFont("monospace", 18)
        self.active = False
        self.error = None

    def start(self):
        self.active = True
        self.cursor = len(self.text)
        pygame.key.start_text_input()

    def stop(self):
        self.active = False
        pygame.key.stop_text_input()

    def handle_event(self, event):
        """Returns 'submit', 'cancel', or None."""
        if not self.active:
            return None
        if event.type == pygame.TEXTINPUT:
            self.text = self.text[: self.cursor] + event.text + self.text[self.cursor :]
            self.cursor += len(event.text)
            return None
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_RETURN or event.key == pygame.K_KP_ENTER:
                return "submit"
            if event.key == pygame.K_ESCAPE:
                return "cancel"
            if event.key == pygame.K_BACKSPACE and self.cursor > 0:
                self.text = self.text[: self.cursor - 1] + self.text[self.cursor :]
                self.cursor -= 1
            elif event.key == pygame.K_DELETE and self.cursor < len(self.text):
                self.text = self.text[: self.cursor] + self.text[self.cursor + 1 :]
            elif event.key == pygame.K_LEFT and self.cursor > 0:
                self.cursor -= 1
            elif event.key == pygame.K_RIGHT and self.cursor < len(self.text):
                self.cursor += 1
            elif event.key == pygame.K_HOME:
                self.cursor = 0
            elif event.key == pygame.K_END:
                self.cursor = len(self.text)
        return None

    def draw(self, surface, pos, width=520, color=(230, 230, 230), bg=(30, 30, 40)):
        x, y = pos
        box = pygame.Rect(x, y, width, 30)
        pygame.draw.rect(surface, bg, box, border_radius=4)
        border = (255, 120, 120) if self.error else (90, 90, 110)
        pygame.draw.rect(surface, border, box, width=1, border_radius=4)

        label_surf = self.font.render(self.label, True, (150, 150, 170))
        surface.blit(label_surf, (x, y - 20))

        text_surf = self.font.render(self.text, True, color)
        surface.blit(text_surf, (x + 8, y + 6))

        if self.active and (pygame.time.get_ticks() // 500) % 2 == 0:
            cursor_x = x + 8 + self.font.size(self.text[: self.cursor])[0]
            pygame.draw.line(surface, color, (cursor_x, y + 5), (cursor_x, y + 24), 1)

        if self.error:
            err_surf = self.font.render(self.error, True, (255, 120, 120))
            surface.blit(err_surf, (x, y + 34))

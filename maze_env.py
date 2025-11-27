import pygame
import numpy as np
import random  # Artık kullanılmıyor ama kalsa da olur

# --- DEĞİŞİKLİK: Haritayı 5x5'e küçült ---
CELL_SIZE = 40
MAZE_WIDTH = 5
MAZE_HEIGHT = 5
WINDOW_SIZE = (MAZE_WIDTH * CELL_SIZE, MAZE_HEIGHT * CELL_SIZE)

# --- Renkler (Değişiklik yok) ---
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)  # Hedef
RED = (255, 0, 0)  # Ajan
BLUE = (0, 0, 255)  # Duvarlar


class MazeEnv:
    def __init__(self):
        pygame.init()

        self.MAZE_WIDTH = MAZE_WIDTH
        self.MAZE_HEIGHT = MAZE_HEIGHT

        pygame.display.set_caption("DRL Labirent Projesi (Basit)")
        self.screen = pygame.display.set_mode(WINDOW_SIZE)

        # --- DEĞİŞİKLİK: Tek, sabit, basit 5x5 harita ---
        self.maze = np.zeros((self.MAZE_HEIGHT, self.MAZE_WIDTH))
        # Sadece basit bir engel
        self.maze[2, 1:4] = 1

        # --- DEĞİŞİKLİK: Sabit konumlar ---
        self.start_pos = (0, 0)
        self.target_pos = (self.MAZE_HEIGHT - 1, self.MAZE_WIDTH - 1)  # (4, 4)
        self.agent_pos = self.start_pos

        # Eylem alanı
        self.action_space = 4

        # CNN için State Boyutu (Artık 5x5x3)
        self.state_size = (self.MAZE_HEIGHT, self.MAZE_WIDTH, 3)

        # Ödüller (Değişiklik yok)
        self.REWARD_GOAL = 100
        self.REWARD_WALL = -5
        self.REWARD_STEP = -0.1

    # --- SİLİNDİ: _create_maze_layouts() ---
    # --- SİLİNDİ: _get_random_empty_cell() ---

    def _get_state_image(self):
        """
        Durumu 3 kanallı (5, 5, 3) matris olarak döndürür.
        (Bu fonksiyonun mantığı aynı, sadece boyutu değişti)
        """
        image = np.zeros(self.state_size)
        image[:, :, 0] = self.maze
        r, c = self.agent_pos
        image[r, c, 1] = 1.0
        r, c = self.target_pos
        image[r, c, 2] = 1.0
        return image

    def reset(self):
        """
        Çevreyi sıfırlar.
        DEĞİŞİKLİK: Ajanı sabit başlangıç konumuna (0,0) döndürür.
        """
        self.agent_pos = self.start_pos
        return self._get_state_image()

    def step(self, action):
        """ (Mantıkta değişiklik yok) """
        r, c = self.agent_pos

        if action == 0:
            r -= 1
        elif action == 1:
            r += 1
        elif action == 2:
            c -= 1
        elif action == 3:
            c += 1
        else:
            raise ValueError("Geçersiz eylem!")

        reward = self.REWARD_STEP
        done = False

        if r < 0 or r >= self.MAZE_HEIGHT or c < 0 or c >= self.MAZE_WIDTH:
            reward = self.REWARD_WALL
        elif self.maze[r, c] == 1:
            reward = self.REWARD_WALL
        else:
            self.agent_pos = (r, c)  # Hareket et

        if self.agent_pos == self.target_pos:
            reward = self.REWARD_GOAL
            done = True

        new_state = self._get_state_image()
        return new_state, reward, done

    def render(self):
        """ (Mantıkta değişiklik yok) """
        self.screen.fill(BLACK)
        for r in range(self.MAZE_HEIGHT):
            for c in range(self.MAZE_WIDTH):
                rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                cell_type = self.maze[r, c]
                if cell_type == 1:
                    pygame.draw.rect(self.screen, BLUE, rect)
                else:
                    pygame.draw.rect(self.screen, WHITE, rect, 1)

        target_rect = pygame.Rect(self.target_pos[1] * CELL_SIZE, self.target_pos[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE)
        pygame.draw.rect(self.screen, GREEN, target_rect)

        agent_rect = pygame.Rect(self.agent_pos[1] * CELL_SIZE, self.agent_pos[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE)
        pygame.draw.rect(self.screen, RED, agent_rect)

        pygame.display.flip()

    def close(self):
        """ (Mantıkta değişiklik yok) """
        pygame.quit()


# --- TEST KODU (Dokunmanıza gerek yok, çalışır) ---
if __name__ == "__main__":

    env = MazeEnv()
    state = env.reset()
    print(f"Başlangıç state'inin şekli (shape): {state.shape}")

    running = True
    clock = pygame.time.Clock()
    print("Pygame penceresi açılıyor (5x5)...")

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                action = -1
                if event.key == pygame.K_UP:
                    action = 0
                elif event.key == pygame.K_DOWN:
                    action = 1
                elif event.key == pygame.K_LEFT:
                    action = 2
                elif event.key == pygame.K_RIGHT:
                    action = 3

                if action != -1:
                    yeni_durum, odul, bitti = env.step(action)
                    print(f"Eylem: {action}, Yeni Konum (ajan): {env.agent_pos}, Ödül: {odul}, Bitti: {bitti}")

                    if bitti:
                        print("--- HEDEFE ULAŞILDI! ---")
                        state = env.reset()

        env.render()
        clock.tick(10)

    env.close()
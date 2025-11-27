import pygame
from maze_env import MazeEnv
from dqn_agent import DQNAgent
import numpy as np
import matplotlib.pyplot as plt

# --- DEĞİŞİKLİK: Hızlı test için parametreler ---
EPISODES = 200
MAX_STEPS_PER_EPISODE = 100  # 5x5 harita için 100 adım yeterli
BATCH_SIZE = 32

# --- DEĞİŞİKLİK: Daha sık render ---
RENDER_EVERY = 1
FPS_DURING_RENDER = 10

if __name__ == "__main__":

    env = MazeEnv()
    state_size = env.state_size
    action_size = env.action_space

    agent = DQNAgent(state_size, action_size)

    print("Eğitim Başlıyor (BASİT MOD)...")
    print(f"Çevre: {env.MAZE_WIDTH}x{env.MAZE_HEIGHT}, Durum Boyutu: {state_size}, Eylem Boyutu: {action_size}")
    print(f"Toplam Bölüm: {EPISODES}, Batch Boyutu: {BATCH_SIZE}")
    print(f"Epsilon Decay: {agent.epsilon_decay} (Hızlı azaltma)")

    clock = pygame.time.Clock()
    scores = []

    try:
        for e in range(EPISODES):

            state = env.reset()
            total_reward = 0
            render_this_episode = (e % RENDER_EVERY == 0 or e == EPISODES - 1)  # Her 10'da bir VE SON BÖLÜMDE çiz

            for time in range(MAX_STEPS_PER_EPISODE):

                # "Donma" hatasını engelle
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        print("Kullanıcı eğitimi durdurdu.")
                        raise KeyboardInterrupt

                if render_this_episode:
                    env.render()
                    clock.tick(FPS_DURING_RENDER)

                action = agent.act(state)
                next_state, reward, done = env.step(action)
                total_reward += reward
                agent.remember(state, action, reward, next_state, done)
                state = next_state

                if len(agent.memory) > BATCH_SIZE:
                    agent.replay(BATCH_SIZE)

                if done:
                    break

            scores.append(total_reward)

            if done:
                print(
                    f"Bölüm: {e + 1}/{EPISODES}, Skor: {total_reward:.2f}, Adım: {time}, Epsilon: {agent.epsilon:.3f}")
            else:  # Max adıma ulaşıldıysa
                print(
                    f"Bölüm: {e + 1}/{EPISODES}, Max Adıma Ulaşıldı ({time}). Skor: {total_reward:.2f}, Epsilon: {agent.epsilon:.3f}")

            agent.update_target_model()

            if agent.epsilon > agent.epsilon_min:
                agent.epsilon *= agent.epsilon_decay

    except KeyboardInterrupt:
        print("Eğitim durduruldu.")
    finally:
        print("Eğitim tamamlandı.")
        model_name = "maze_model_simple.weights.h5"  # Model adını değiştirelim
        agent.save(model_name)
        print(f"Basit model '{model_name}' olarak kaydedildi.")
        env.close()

    # --- Grafik Kodu (Değişiklik yok) ---
    print("Öğrenme grafiği oluşturuluyor...")

    # Hareketli ortalamayı son 20 bölüme göre ayarla (toplam 200 olduğu için)
    N = 20
    moving_avg = []

    if len(scores) >= N:
        moving_avg = np.convolve(scores, np.ones(N) / N, mode='valid')

    plt.figure(figsize=(12, 6))
    plt.plot(scores, label='Bölüm Skoru (Ham)', alpha=0.4, color='grey')

    if len(moving_avg) > 0:
        plt.plot(np.arange(N - 1, len(scores)), moving_avg, label=f'{N} Bölümlük Hareketli Ort.', color='blue',
                 linewidth=2)

    plt.title('DQN Ajanı Öğrenme Eğrisi (5x5 Sabit Harita)')
    plt.xlabel('Bölüm (Episode)')
    plt.ylabel('Toplam Ödül')
    plt.legend()
    plt.grid(True)
    plt.savefig('learning_curve_simple.png')
    print(f"Grafik 'learning_curve_simple.png' olarak kaydedildi.")
    plt.show()

    print("Program sonlandı.")
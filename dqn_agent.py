import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from collections import deque
import random


class DQNAgent:
    def __init__(self, state_size, action_size):
        # state_size artık (5, 5, 3)
        self.state_size = state_size
        self.action_size = action_size

        self.memory = deque(maxlen=2000)

        self.gamma = 0.95
        self.learning_rate = 0.001

        self.epsilon = 1.0
        self.epsilon_min = 0.01

        # --- DEĞİŞİKLİK: 200 bölümlük hızlı eğitim için ---
        # Epsilon'un ~150-180 bölümde minimuma inmesini sağlar
        self.epsilon_decay = 0.975
        # -----------------------------------------------

        # Model (CNN)
        self.model = self._build_model_cnn()
        # Hedef Model (Double DQN)
        self.target_model = self._build_model_cnn()
        self.update_target_model()

    def _build_model_cnn(self):
        """
        CNN Modeli (Değişiklik yok)
        Keras, state_size=(5,5,3) girdisini otomatik olarak alır.
        """
        model = keras.Sequential()
        model.add(layers.Input(shape=self.state_size))

        # Conv Katmanları
        model.add(layers.Conv2D(16, (3, 3), activation='relu', padding='same'))
        model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same'))

        # Düzleştirme ve Dense Katmanlar
        model.add(layers.Flatten())
        model.add(layers.Dense(64, activation='relu'))

        # Çıktı Katmanı
        model.add(layers.Dense(self.action_size, activation='linear'))

        model.compile(loss='mse',
                      optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate))
        return model

    def update_target_model(self):
        """ (Değişiklik yok) """
        self.target_model.set_weights(self.model.get_weights())

    def remember(self, state, action, reward, next_state, done):
        """ (Değişiklik yok) """
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        """ (Değişiklik yok, sadece state şekli (5,5,3) oldu) """
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)

        # state'i (5, 5, 3) -> (1, 5, 5, 3) yap
        state = np.expand_dims(state, axis=0)
        act_values = self.model.predict(state, verbose=0)
        return np.argmax(act_values[0])

    def replay(self, batch_size):
        """ (Mantıkta değişiklik yok) """

        if len(self.memory) < batch_size:
            return

        minibatch = random.sample(self.memory, batch_size)

        states = np.array([t[0] for t in minibatch])
        actions = np.array([t[1] for t in minibatch])
        rewards = np.array([t[2] for t in minibatch])
        next_states = np.array([t[3] for t in minibatch])
        dones = np.array([t[4] for t in minibatch])

        # Double DQN mantığı (Değişiklik yok)
        target = self.model.predict(states, verbose=0)
        q_values_next_state_main = self.model.predict(next_states, verbose=0)
        q_values_next_state_target = self.target_model.predict(next_states, verbose=0)

        for i in range(batch_size):
            if dones[i]:
                target[i][actions[i]] = rewards[i]
            else:
                action_best = np.argmax(q_values_next_state_main[i])
                target_q_value = q_values_next_state_target[i][action_best]
                target[i][actions[i]] = rewards[i] + self.gamma * target_q_value

        self.model.fit(states, target, epochs=1, verbose=0)

    def load(self, name):
        self.model.load_weights(name)

    def save(self, name):
        self.model.save_weights(name)


# --- TEST KODU (Artık gerekli değil, silebilirsiniz veya bırakabilirsiniz) ---
if __name__ == "__main__":
    print("Agent test kodu... (train.py dosyasını çalıştırın)")
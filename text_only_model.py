# """
# text_only_model.py
# ========================
# Двовежна модель, що використовує ЛИШЕ текстові SBERT-вектори -- тобто
# архітектурний та функціональний еквівалент TwoTowerRecommender з курсової
# роботи, переписаний у стилі цього проєкту (спільний ModelConfig,
# однакові tower_dims/dropout/l2/learning_rate з гібридною моделлю).

# Навіщо цей файл потрібен окремо від model.HybridTwoTower:
#     Щоб отримати в магістерській роботі коректну трикутну таблицю
#         Baseline (сира cosine) / Text-only Two-Tower / Hybrid Two-Tower
#     обидві навчені моделі (text-only і hybrid) повинні:
#       (а) мати однакову глибину/регуляризацію мережі (інакше різниця
#           в метриках може пояснюватись не наявністю графа, а просто
#           іншою архітектурою) -- тому tower_dims/dropout/l2/lr беруться
#           з того самого ModelConfig, що й у HybridTwoTower;
#       (б) навчатись на ТИХ САМИХ парах (cv, vacancy, label) -- тому
#           в main.py text-only модель навчається на тих самих
#           pairs['cv_text']/pairs['vac_text']/pairs['y'], що були згенеровані
#           один раз для обох моделей (training_pairs.to_text_only_inputs).

# Єдина архітектурна відмінність від HybridTwoTower -- відсутність графової
# гілки: вхід одразу йде в каскад Dense-шарів, без модального злиття.
# """

# import numpy as np
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers

# from config import ModelConfig

# np.random.seed(42)
# tf.random.set_seed(42)


# def _build_text_only_branch(text_input, cfg: ModelConfig, prefix: str):
#     x = text_input
#     for i, dim in enumerate(cfg.tower_dims):
#         x = layers.Dense(
#             dim, activation='relu',
#             kernel_regularizer=keras.regularizers.l2(cfg.l2_lambda),
#             name=f'{prefix}_dense_{i}'
#         )(x)
#         x = layers.BatchNormalization(name=f'{prefix}_bn_{i}')(x)
#         x = layers.Dropout(cfg.dropout_rate, name=f'{prefix}_dropout_{i}')(x)

#     x = layers.Dense(cfg.tower_dims[-1], activation='linear',
#                       name=f'{prefix}_output')(x)
#     x = layers.Lambda(lambda v: tf.nn.l2_normalize(v, axis=1),
#                        name=f'{prefix}_l2norm')(x)
#     return x


# class TextOnlyTwoTower:
#     """Еквівалент TwoTowerRecommender з курсової -- лише текстова модальність."""

#     def __init__(self, cfg: ModelConfig):
#         self.cfg = cfg
#         self.model = None
#         self.cv_tower = None
#         self.vac_tower = None
#         self.history = None

#     def build(self):
#         cfg = self.cfg
#         cv_text_in = layers.Input(shape=(cfg.text_dim,), name='cv_text')
#         vac_text_in = layers.Input(shape=(cfg.text_dim,), name='vac_text')

#         cv_out = _build_text_only_branch(cv_text_in, cfg, 'cv_text_only')
#         vac_out = _build_text_only_branch(vac_text_in, cfg, 'vac_text_only')

#         similarity = layers.Dot(axes=1, name='dot')([cv_out, vac_out])
#         output = layers.Activation('sigmoid', name='match_probability')(similarity)

#         self.model = keras.Model(
#             inputs=[cv_text_in, vac_text_in], outputs=output,
#             name='text_only_two_tower',
#         )
#         self.cv_tower = keras.Model(cv_text_in, cv_out, name='cv_text_only_tower')
#         self.vac_tower = keras.Model(vac_text_in, vac_out, name='vac_text_only_tower')

#         self.model.compile(
#             optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
#             loss='binary_crossentropy', metrics=['accuracy', 'AUC'],
#         )
#         print("Text-only модель побудована")
#         return self.model

#     def summary(self):
#         self.model.summary()

#     def fit(self, train_inputs, y_train, val_inputs, y_val):
#         callbacks = [
#             keras.callbacks.EarlyStopping(
#                 monitor='val_loss', patience=5,
#                 restore_best_weights=True, verbose=1,
#             ),
#             keras.callbacks.ReduceLROnPlateau(
#                 monitor='val_loss', factor=0.5, patience=3,
#                 min_lr=1e-6, verbose=1,
#             ),
#         ]
#         self.history = self.model.fit(
#             train_inputs, y_train,
#             validation_data=(val_inputs, y_val),
#             epochs=self.cfg.epochs, batch_size=self.cfg.batch_size,
#             callbacks=callbacks, verbose=1,
#         )
#         return self.history

#     def encode_cv(self, text_emb):
#         return self.cv_tower.predict(text_emb, verbose=0)

#     def encode_vacancy(self, text_emb):
#         return self.vac_tower.predict(text_emb, verbose=0)

#     def save(self, path='text_only_two_tower'):
#         self.model.save(f'{path}_full.keras')
#         self.cv_tower.save(f'{path}_cv.keras')
#         self.vac_tower.save(f'{path}_vac.keras')

#     def load(self, path='text_only_two_tower'):
#         self.model = keras.models.load_model(f'{path}_full.keras')
#         self.cv_tower = keras.models.load_model(f'{path}_cv.keras')
#         self.vac_tower = keras.models.load_model(f'{path}_vac.keras')
#         return self


"""
text_only_model.py
========================
Двовежна модель, що використовує ЛИШЕ текстові SBERT-вектори -- тобто
архітектурний та функціональний еквівалент TwoTowerRecommender з курсової
роботи, переписаний у стилі цього проєкту (спільний ModelConfig,
однакові tower_dims/dropout/l2/learning_rate з гібридною моделлю).

Навіщо цей файл потрібен окремо від model.HybridTwoTower:
    Щоб отримати в магістерській роботі коректну трикутну таблицю
        Baseline (сира cosine) / Text-only Two-Tower / Hybrid Two-Tower
    обидві навчені моделі (text-only і hybrid) повинні:
      (а) мати однакову глибину/регуляризацію мережі (інакше різниця
          в метриках може пояснюватись не наявністю графа, а просто
          іншою архітектурою) -- тому tower_dims/dropout/l2/lr беруться
          з того самого ModelConfig, що й у HybridTwoTower;
      (б) навчатись на ТИХ САМИХ парах (cv, vacancy, label) -- тому
          в main.py text-only модель навчається на тих самих
          pairs['cv_text']/pairs['vac_text']/pairs['y'], що були згенеровані
          один раз для обох моделей (training_pairs.to_text_only_inputs).

Єдина архітектурна відмінність від HybridTwoTower -- відсутність графової
гілки: вхід одразу йде в каскад Dense-шарів, без модального злиття.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import ModelConfig

np.random.seed(42)
tf.random.set_seed(42)


def _build_text_only_branch(text_input, cfg: ModelConfig, prefix: str):
    x = text_input
    for i, dim in enumerate(cfg.tower_dims):
        x = layers.Dense(
            dim, activation='relu',
            kernel_regularizer=keras.regularizers.l2(cfg.l2_lambda),
            name=f'{prefix}_dense_{i}'
        )(x)
        x = layers.BatchNormalization(name=f'{prefix}_bn_{i}')(x)
        x = layers.Dropout(cfg.dropout_rate, name=f'{prefix}_dropout_{i}')(x)

    x = layers.Dense(cfg.tower_dims[-1], activation='linear',
                      name=f'{prefix}_output')(x)
    x = layers.Lambda(lambda v: tf.nn.l2_normalize(v, axis=1),
                       name=f'{prefix}_l2norm')(x)
    return x


class TextOnlyTwoTower:
    """Еквівалент TwoTowerRecommender з курсової -- лише текстова модальність."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.model = None
        self.cv_tower = None
        self.vac_tower = None
        self.history = None

    def build(self):
        cfg = self.cfg
        cv_text_in = layers.Input(shape=(cfg.text_dim,), name='cv_text')
        vac_text_in = layers.Input(shape=(cfg.text_dim,), name='vac_text')

        cv_out = _build_text_only_branch(cv_text_in, cfg, 'cv_text_only')
        vac_out = _build_text_only_branch(vac_text_in, cfg, 'vac_text_only')

        similarity = layers.Dot(axes=1, name='dot')([cv_out, vac_out])
        # Скалярний добуток нормалізованих векторів лежить у [-1, 1]; без
        # масштабування сигмоїда обмежена діапазоном ~[0.27, 0.73]. Ділення
        # на температуру tau розтягує аргумент до [-1/tau, 1/tau].
        logits = layers.Rescaling(1.0 / cfg.temperature, name='temperature')(similarity)
        output = layers.Activation('sigmoid', name='match_probability')(logits)

        self.model = keras.Model(
            inputs=[cv_text_in, vac_text_in], outputs=output,
            name='text_only_two_tower',
        )
        self.cv_tower = keras.Model(cv_text_in, cv_out, name='cv_text_only_tower')
        self.vac_tower = keras.Model(vac_text_in, vac_out, name='vac_text_only_tower')

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
            loss='binary_crossentropy', metrics=['accuracy', 'AUC'],
        )
        print("Text-only модель побудована")
        return self.model

    def summary(self):
        self.model.summary()

    def fit(self, train_inputs, y_train, val_inputs, y_val):
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=5,
                restore_best_weights=True, verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=3,
                min_lr=1e-6, verbose=1,
            ),
        ]
        self.history = self.model.fit(
            train_inputs, y_train,
            validation_data=(val_inputs, y_val),
            epochs=self.cfg.epochs, batch_size=self.cfg.batch_size,
            callbacks=callbacks, verbose=1,
        )
        return self.history

    def encode_cv(self, text_emb):
        return self.cv_tower.predict(text_emb, verbose=0)

    def encode_vacancy(self, text_emb):
        return self.vac_tower.predict(text_emb, verbose=0)

    def save(self, path='text_only_two_tower'):
        self.model.save(f'{path}_full.keras')
        self.cv_tower.save(f'{path}_cv.keras')
        self.vac_tower.save(f'{path}_vac.keras')

    def load(self, path='text_only_two_tower'):
        self.model = keras.models.load_model(f'{path}_full.keras')
        self.cv_tower = keras.models.load_model(f'{path}_cv.keras')
        self.vac_tower = keras.models.load_model(f'{path}_vac.keras')
        return self
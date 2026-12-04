
"""
model.py
========================
HybridTwoTower: двовежна мережа, де кожна вежа приймає ДВА входи
(текстовий SBERT-вектор та графовий Node2Vec-вектор), окремо
проєктує кожен у спільний проміжний простір, зливає їх, і далі
пропускає через каскад Dense-шарів з BatchNorm/Dropout/L2 -- за
тими ж принципами регуляризації, що й у базовій (курсовій) моделі.

    text_input  --> Dense(proj) --> BN --\
                                            concat --> [Dense-BN-Dropout]xN --> L2norm --> вихід вежі
    graph_input --> Dense(proj) --> BN --/

Схожість двох веж: dot product нормалізованих векторів = cosine similarity,
поділена на температуру tau, далі Sigmoid -> ймовірність релевантності пари
(бінарна крос-ентропія).
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import ModelConfig

np.random.seed(42)
tf.random.set_seed(42)


def _build_tower_branch(text_input, graph_input, cfg: ModelConfig, prefix: str):
    text_proj = layers.Dense(
        cfg.projection_dim, activation='relu',
        kernel_regularizer=keras.regularizers.l2(cfg.l2_lambda),
        name=f'{prefix}_text_proj'
    )(text_input)
    text_proj = layers.BatchNormalization(name=f'{prefix}_text_proj_bn')(text_proj)

    graph_proj = layers.Dense(
        cfg.projection_dim, activation='relu',
        kernel_regularizer=keras.regularizers.l2(cfg.l2_lambda),
        name=f'{prefix}_graph_proj'
    )(graph_input)
    graph_proj = layers.BatchNormalization(name=f'{prefix}_graph_proj_bn')(graph_proj)

    x = layers.Concatenate(name=f'{prefix}_concat')([text_proj, graph_proj])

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


class HybridTwoTower:

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.model = None
        self.cv_tower = None
        self.vac_tower = None
        self.history = None

    def build(self):
        cfg = self.cfg
        cv_text_in = layers.Input(shape=(cfg.text_dim,), name='cv_text')
        cv_graph_in = layers.Input(shape=(cfg.graph_dim,), name='cv_graph')
        vac_text_in = layers.Input(shape=(cfg.text_dim,), name='vac_text')
        vac_graph_in = layers.Input(shape=(cfg.graph_dim,), name='vac_graph')

        cv_out = _build_tower_branch(cv_text_in, cv_graph_in, cfg, 'cv')
        vac_out = _build_tower_branch(vac_text_in, vac_graph_in, cfg, 'vac')

        similarity = layers.Dot(axes=1, name='dot')([cv_out, vac_out])
        # Скалярний добуток нормалізованих векторів лежить у [-1, 1]; без
        # масштабування сигмоїда обмежена діапазоном ~[0.27, 0.73]. Ділення
        # на температуру tau розтягує аргумент до [-1/tau, 1/tau].
        logits = layers.Rescaling(1.0 / cfg.temperature, name='temperature')(similarity)
        output = layers.Activation('sigmoid', name='match_probability')(logits)

        self.model = keras.Model(
            inputs=[cv_text_in, cv_graph_in, vac_text_in, vac_graph_in],
            outputs=output, name='hybrid_two_tower',
        )
        self.cv_tower = keras.Model([cv_text_in, cv_graph_in], cv_out, name='cv_tower')
        self.vac_tower = keras.Model([vac_text_in, vac_graph_in], vac_out, name='vac_tower')

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
            loss='binary_crossentropy', metrics=['accuracy', 'AUC'],
        )
        print("Гібридна модель побудована")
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

    def encode_cv(self, text_emb, graph_emb):
        return self.cv_tower.predict([text_emb, graph_emb], verbose=0)

    def encode_vacancy(self, text_emb, graph_emb):
        return self.vac_tower.predict([text_emb, graph_emb], verbose=0)

    def save(self, path='hybrid_two_tower'):
        self.model.save(f'{path}_full.keras')
        self.cv_tower.save(f'{path}_cv.keras')
        self.vac_tower.save(f'{path}_vac.keras')

    def load(self, path='hybrid_two_tower'):
        self.model = keras.models.load_model(f'{path}_full.keras')
        self.cv_tower = keras.models.load_model(f'{path}_cv.keras')
        self.vac_tower = keras.models.load_model(f'{path}_vac.keras')
        return self
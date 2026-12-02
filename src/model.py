"""Two-tower (Siamese) compatibility ranker.

One shared tower embeds each rider's 14-dim encoding; a symmetric head scores
the pair from [|e_a - e_b|, e_a * e_b], so score(a, b) == score(b, a) by
construction. Unlike the |a-b| baseline, the towers see raw feature LEVELS,
so level-dependent label structure (e.g. max pace) is learnable.
"""
import tensorflow as tf
from tensorflow.keras.layers import (Concatenate, Dense, Dropout, Input,
                                     Lambda, Multiply)
from tensorflow.keras.models import Model


def build_two_tower(input_dim, tower_units, head_units, dropout_rate,
                    l2_reg, seed):
    reg = tf.keras.regularizers.l2(l2_reg) if l2_reg else None
    init = tf.keras.initializers.HeNormal(seed=seed)

    tower_in = Input(shape=(input_dim,))                      # (batch, 14)
    hidden = tower_in
    for units in tower_units[:-1]:
        hidden = Dense(units, activation="relu", kernel_initializer=init,
                       kernel_regularizer=reg)(hidden)
        hidden = Dropout(dropout_rate)(hidden)
    embedding = Dense(tower_units[-1], kernel_initializer=init,
                      kernel_regularizer=reg)(hidden)         # (batch, emb)
    tower = Model(tower_in, embedding, name="tower")          # shared weights

    rider_a = Input(shape=(input_dim,), name="rider_a")
    rider_b = Input(shape=(input_dim,), name="rider_b")
    emb_a = tower(rider_a)                                    # (batch, emb)
    emb_b = tower(rider_b)                                    # (batch, emb)
    diff = Lambda(lambda t: tf.abs(t[0] - t[1]))([emb_a, emb_b])
    prod = Multiply()([emb_a, emb_b])
    pair = Concatenate()([diff, prod])                        # (batch, 2*emb)
    for units in head_units:
        pair = Dense(units, activation="relu", kernel_initializer=init,
                     kernel_regularizer=reg)(pair)
    score = Dense(1, activation="sigmoid")(pair)              # (batch, 1)
    return Model([rider_a, rider_b], score, name="two_tower")

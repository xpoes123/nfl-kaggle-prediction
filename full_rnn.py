# %% [code] {"execution":{"iopub.status.busy":"2025-11-09T04:00:56.425067Z","iopub.execute_input":"2025-11-09T04:00:56.425483Z","iopub.status.idle":"2025-11-09T04:01:22.034161Z","shell.execute_reply.started":"2025-11-09T04:00:56.425450Z","shell.execute_reply":"2025-11-09T04:01:22.033245Z"}}
from pathlib import Path
import pandas as pd
import numpy as np

# TRAIN_DIR     = Path("/kaggle/input/nfl-big-data-bowl-2026-prediction/train")  # change if needed
TRAIN_DIR   = Path("/Users/David/CS/hobbies/sports/football/kaggle_prediction/train")
INPUT_GLOB    = "input_2023_w*.csv"
OUTPUT_GLOB   = "output_2023_w*.csv"
FIELD_LENGTH  = 120.0
INCLUDE_BALL  = True
STANDARDIZE   = True
WINDOW        = 10
MAX_ACTORS    = 6

df_in_raw  = pd.concat([pd.read_csv(p) for p in sorted(TRAIN_DIR.glob(INPUT_GLOB))], ignore_index=True)
df_out_raw = pd.concat([pd.read_csv(p) for p in sorted(TRAIN_DIR.glob(OUTPUT_GLOB))], ignore_index=True)


# %% [code] {"execution":{"iopub.status.busy":"2025-11-09T04:01:22.036243Z","iopub.execute_input":"2025-11-09T04:01:22.036701Z","iopub.status.idle":"2025-11-09T04:01:22.048370Z","shell.execute_reply.started":"2025-11-09T04:01:22.036664Z","shell.execute_reply":"2025-11-09T04:01:22.047155Z"}}
import numpy as np
import pandas as pd

# Choose roster for a play: targeted receiver first (if available), then others from output list.
def build_actor_roster(df_in_raw, df_out_play, max_actors=6):
    """
    df_out_play: output rows for one (game_id, play_id), multiple nfl_id and frame_ids.
    We select which nfl_id to track for this play.
    Priority: targeted receiver first (from df_in_raw), then others in df_out order.
    """
    g, p = int(df_out_play.game_id.iloc[0]), int(df_out_play.play_id.iloc[0])

    # Find targeted receiver nfl_id if present
    trg = (
        df_in_raw[(df_in_raw.game_id==g) & (df_in_raw.play_id==p)]
        .loc[lambda d: d['player_role'].astype(str).str.lower().eq('targeted receiver')]
        ['nfl_id'].dropna().astype(int).unique().tolist()
    )
    trg_id = trg[0] if trg else None

    # All nfl_ids that appear in outputs for this play
    out_ids = df_out_play['nfl_id'].dropna().astype(int).unique().tolist()

    # Put targeted receiver first if in outputs
    roster = []
    if (trg_id is not None) and (trg_id in out_ids):
        roster.append(trg_id)

    # Fill with remaining ids
    for nid in out_ids:
        if nid not in roster:
            roster.append(nid)

    # Truncate/pad
    roster = roster[:max_actors]
    if len(roster) < max_actors:
        roster += [0] * (max_actors - len(roster))  # 0 = PAD nfl_id
    return roster  # length == max_actors

def ensure_left_to_right(df, field_length=120.0):
    if 'play_direction' in df.columns and 'x' in df.columns:
        left_m = df['play_direction'].astype(str).str.lower().eq('left')
        df.loc[left_m, 'x'] = field_length - pd.to_numeric(df.loc[left_m,'x'], errors='coerce')
    return df

def add_velocities(df):
    df = df.sort_values(['game_id','play_id','nfl_id','frame_id']).reset_index(drop=True)
    df[['vx','vy']] = df.groupby(['game_id','play_id','nfl_id'])[['x','y']].diff().fillna(0.0)
    return df

def add_rel_ball(df):
    if {'ball_land_x','ball_land_y','x','y'}.issubset(df.columns):
        df['r_ball_x'] = pd.to_numeric(df['ball_land_x'], errors='coerce') - df['x']
        df['r_ball_y'] = pd.to_numeric(df['ball_land_y'], errors='coerce') - df['y']
    return df


# %% [code] {"execution":{"iopub.status.busy":"2025-11-09T04:01:22.049438Z","iopub.execute_input":"2025-11-09T04:01:22.049760Z","iopub.status.idle":"2025-11-09T04:06:28.171904Z","shell.execute_reply.started":"2025-11-09T04:01:22.049739Z","shell.execute_reply":"2025-11-09T04:06:28.171240Z"}}
# EXPECTED INPUTS:
# df_in_raw  : concatenated input_2023_w*.csv (pre-throw)
# df_out_raw : concatenated output_2023_w*.csv (post-throw)

# 1) Normalize orientation, compute velocities, relative ball (if present).
df_in_prep = ensure_left_to_right(df_in_raw.copy(), field_length=FIELD_LENGTH)
df_out_prep = ensure_left_to_right(df_out_raw.copy(), field_length=FIELD_LENGTH)

df_in_prep = add_velocities(df_in_prep)
if INCLUDE_BALL:
    df_in_prep = add_rel_ball(df_in_prep)

# 2) Feature list per actor per frame
base_feats = ['x','y','vx','vy']
ball_feats = ['r_ball_x','r_ball_y'] if INCLUDE_BALL and {'r_ball_x','r_ball_y'}.issubset(df_in_prep.columns) else []
actor_feats = base_feats + ball_feats  # per-actor features
F_actor = len(actor_feats)

# 3) Global scaling on per-actor features
feat_array = df_in_prep[actor_feats].to_numpy(dtype=np.float32)
if STANDARDIZE:
    X_mu = feat_array.mean(axis=0, keepdims=True).astype(np.float32)
    X_sd = (feat_array.std(axis=0, keepdims=True) + 1e-8).astype(np.float32)
else:
    X_mu = np.zeros((1, F_actor), dtype=np.float32)
    X_sd = np.ones((1, F_actor), dtype=np.float32)

def zscore(vals):
    return (vals - X_mu) / X_sd

# 4) For each (game,play), build:
#    - roster (length MAX_ACTORS)
#    - Encoder input: last WINDOW pre-throw frames, concatenated across actors
#        shape (WINDOW, MAX_ACTORS * F_actor)
#    - Decoder targets: post-throw positions for these actors for 1..num_frames_output
#        shape (T_out, MAX_ACTORS, 2), with mask for padded actors
examples = []

# Pull num_frames_output from inputs (one per player; use the max per play for the decoder length).
# Alternatively, if provided consistently per (game,play,nfl_id).
num_frames_map = (
    df_in_raw.dropna(subset=['num_frames_output'])
            .groupby(['game_id','play_id'])['num_frames_output']
            .max()
            .to_dict()
)

# Index pre-throw by keys to speed lookup
# We’ll need the last WINDOW frames BEFORE the ball release for each actor.
# df_in_raw stops exactly at release (by competition design), so use its tail frames.
group_in = df_in_prep.groupby(['game_id','play_id','nfl_id'], sort=False)

for (g,p), df_out_play in df_out_prep.groupby(['game_id','play_id'], sort=False):
    # Decide how many frames to produce for this play:
    T_out = int(num_frames_map.get((g,p), df_out_play['frame_id'].max()))
    if T_out <= 0:
        continue

    roster = build_actor_roster(df_in_raw, df_out_play, max_actors=MAX_ACTORS)

    # Build encoder frames for each actor
    # For each actor: take last WINDOW frames from df_in_prep for that (g,p,actor), zscore features.
    enc_stack = []  # list of (WINDOW, F_actor) per actor, padded with zeros if needed
    last_known_xy = []  # absolute (x,y) at the final pre-throw frame for each actor (for decoder init)
    actor_mask = []     # 1 if real actor id, 0 if padding

    for nid in roster:
        if nid == 0:  # PAD
            enc_stack.append(np.zeros((WINDOW, F_actor), dtype=np.float32))
            last_known_xy.append(np.zeros((2,), dtype=np.float32))
            actor_mask.append(0.0)
            continue

        key = (g,p,nid)
        if key not in group_in.groups:
            # actor missing in pre-throw (rare) -> pad
            enc_stack.append(np.zeros((WINDOW, F_actor), dtype=np.float32))
            last_known_xy.append(np.zeros((2,), dtype=np.float32))
            actor_mask.append(0.0)
            continue

        gin = group_in.get_group(key).sort_values('frame_id')
        if len(gin) < WINDOW:
            # not enough frames -> take tail and left-pad with zeros
            tail = gin.tail(WINDOW)
            pad = np.zeros((WINDOW - len(tail), F_actor), dtype=np.float32)
            feat = tail[actor_feats].to_numpy(dtype=np.float32)
            enc = np.vstack([pad, zscore(feat)])
            # last known absolute xy from last row of gin
            xy = tail[['x','y']].to_numpy(dtype=np.float32)[-1]
        else:
            tail = gin.tail(WINDOW)
            feat = tail[actor_feats].to_numpy(dtype=np.float32)
            enc = zscore(feat)
            xy = tail[['x','y']].to_numpy(dtype=np.float32)[-1]

        enc_stack.append(enc)
        last_known_xy.append(xy)
        actor_mask.append(1.0)

    # (WINDOW, MAX_ACTORS, F_actor) -> flatten actors into feature dim for the encoder RNN
    enc_tensor = np.stack(enc_stack, axis=1)  # (WINDOW, MAX_ACTORS, F_actor)
    enc_flat   = enc_tensor.reshape(WINDOW, MAX_ACTORS * F_actor).astype(np.float32)
    last_known_xy = np.stack(last_known_xy, axis=0).astype(np.float32)  # (MAX_ACTORS, 2)
    actor_mask    = np.asarray(actor_mask, dtype=np.float32)            # (MAX_ACTORS,)

    # Decoder targets from df_out_prep for this roster for frames 1..T_out
    # Build a (T_out, MAX_ACTORS, 2) with masks
    Y = np.zeros((T_out, MAX_ACTORS, 2), dtype=np.float32)
    Y_mask = np.zeros((T_out, MAX_ACTORS), dtype=np.float32)

    # Index output positions per actor
    out_by_actor = {
        nid: grp.sort_values('frame_id')[['frame_id','x','y']].to_numpy(dtype=np.float32)
        for nid, grp in df_out_play.groupby('nfl_id', sort=False)
    }

    for a, nid in enumerate(roster):
        if nid == 0 or nid not in out_by_actor:
            continue
        arr = out_by_actor[nid]    # rows: [frame_id, x, y]
        # frame_id goes 1..T_out (per problem spec). We map into 0-based.
        for r in arr:
            f_id = int(r[0])
            if 1 <= f_id <= T_out:
                Y[f_id-1, a, 0] = r[1]
                Y[f_id-1, a, 1] = r[2]
                Y_mask[f_id-1, a] = 1.0

    examples.append({
        "key": (g,p),
        "roster": roster,
        "enc_in": enc_flat,           # (WINDOW, MAX_ACTORS*F_actor)
        "dec_init_xy": last_known_xy, # (MAX_ACTORS, 2)
        "actor_mask": actor_mask,     # (MAX_ACTORS,)
        "Y": Y,                       # (T_out, MAX_ACTORS, 2)
        "Y_mask": Y_mask,             # (T_out, MAX_ACTORS)
        "T_out": T_out,
        "F_actor": F_actor
    })

len(examples)


# %% [code] {"execution":{"iopub.status.busy":"2025-11-09T04:06:28.172675Z","iopub.execute_input":"2025-11-09T04:06:28.172892Z","iopub.status.idle":"2025-11-09T04:06:28.187273Z","shell.execute_reply.started":"2025-11-09T04:06:28.172874Z","shell.execute_reply":"2025-11-09T04:06:28.186377Z"}}
# Encoder: consumes enc_in[t] \in R^{MAX_ACTORS*F_actor}
# Decoder: consumes previous absolute positions for all actors (2 per actor),
#          projects to hidden, then outputs next absolute positions (2 per actor).
# All players are concatenated in a fixed order (the roster); masks ignore padded actors.

H = 128  # hidden size
rng = np.random.default_rng(0)

F_enc = MAX_ACTORS * F_actor              # encoder input size per timestep
F_dec = MAX_ACTORS * 2                    # decoder input size per timestep (absolute xy of all actors)
F_out = MAX_ACTORS * 2                    # decoder output size per timestep

# Encoder params
W_exh = rng.normal(0, 1/np.sqrt(F_enc), size=(H, F_enc)).astype(np.float32)
W_ehh = rng.normal(0, 1/np.sqrt(H),     size=(H, H)).astype(np.float32)
b_eh  = np.zeros(H, dtype=np.float32)

# Decoder params
W_dxh = rng.normal(0, 1/np.sqrt(F_dec), size=(H, F_dec)).astype(np.float32)
W_dhh = rng.normal(0, 1/np.sqrt(H),     size=(H, H)).astype(np.float32)
b_dh  = np.zeros(H, dtype=np.float32)

W_hy  = rng.normal(0, 1/np.sqrt(H),     size=(F_out, H)).astype(np.float32)
b_y   = np.zeros(F_out, dtype=np.float32)

def tanh(x):  return np.tanh(x)
def dtanh(y): return 1.0 - y*y  # y = tanh(z)

def enc_forward(enc_in):
    """
    enc_in: (WINDOW, F_enc)
    returns: (h_T, h_list)
    """
    h = np.zeros(H, dtype=np.float32)
    h_list = [h]
    for t in range(enc_in.shape[0]):
        x = enc_in[t]                         # (F_enc,)
        z = W_exh @ x + W_ehh @ h + b_eh      # (H,)
        h = tanh(z)
        h_list.append(h)
    return h, h_list

def dec_step(prev_xy_flat, h_prev):
    """
    One decoder step.
    prev_xy_flat: (F_dec,) previous absolute positions flattened [actor0_x, actor0_y, actor1_x, actor1_y, ...]
    h_prev: (H,)
    returns: (h_t, y_t_flat)
    """
    z = W_dxh @ prev_xy_flat + W_dhh @ h_prev + b_dh  # (H,)
    h_t = tanh(z)
    y_flat = W_hy @ h_t + b_y                          # (F_out,)
    return h_t, y_flat

def seq2seq_forward(enc_in, dec_init_xy, T_out):
    """
    enc_in    : (WINDOW, F_enc)
    dec_init_xy: (MAX_ACTORS, 2) absolute positions at release (last pre-throw frame)
    T_out     : int, number of post-throw frames to generate
    returns:
        h_list_e: encoder hidden states
        h_list_d: decoder hidden states
        Y_pred  : (T_out, MAX_ACTORS, 2)
        Dec_in  : list of decoder inputs per step (for BPTT)
    """
    # Encode
    h_eT, h_list_e = enc_forward(enc_in)

    # Decode
    Y_pred = np.zeros((T_out, MAX_ACTORS, 2), dtype=np.float32)
    h_d = h_eT
    dec_inputs = []

    prev_xy = dec_init_xy.copy()  # (MAX_ACTORS, 2)
    for t in range(T_out):
        prev_xy_flat = prev_xy.reshape(-1)
        dec_inputs.append(prev_xy_flat)
        h_d, y_flat = dec_step(prev_xy_flat, h_d)
        y = y_flat.reshape(MAX_ACTORS, 2)
        Y_pred[t] = y
        prev_xy = y  # autoregressive
    return h_list_e, h_d, Y_pred, dec_inputs


# %% [code] {"execution":{"iopub.status.busy":"2025-11-09T04:06:28.189400Z","iopub.execute_input":"2025-11-09T04:06:28.190096Z","iopub.status.idle":"2025-11-09T04:06:28.214706Z","shell.execute_reply.started":"2025-11-09T04:06:28.190069Z","shell.execute_reply":"2025-11-09T04:06:28.213667Z"}}
LR = 1e-3
CLIP_NORM = 5.0

def mse_masked(Y_pred, Y_true, mask):
    # Y_*: (T_out, MAX_ACTORS, 2), mask: (T_out, MAX_ACTORS)
    diff = (Y_pred - Y_true) * mask[..., None]
    return 0.5 * float(np.sum(diff * diff)) / (float(np.sum(mask)) + 1e-8)

def train_one_example(example):
    global W_exh, W_ehh, b_eh, W_dxh, W_dhh, b_dh, W_hy, b_y

    enc_in     = example["enc_in"]              # (WINDOW, F_enc)
    dec_init   = example["dec_init_xy"]         # (MAX_ACTORS, 2)
    Y_true     = example["Y"]                   # (T_out, MAX_ACTORS, 2)
    mask       = example["Y_mask"]              # (T_out, MAX_ACTORS)
    T_out      = example["T_out"]

    # ---------- Forward ----------
    h_list_e, h_d_last, Y_pred, dec_inputs = seq2seq_forward(enc_in, dec_init, T_out)

    # ---------- Compute loss ----------
    loss = mse_masked(Y_pred, Y_true, mask)

    # ---------- Backprop ----------
    # Allocate grads
    g_W_exh = np.zeros_like(W_exh); g_W_ehh = np.zeros_like(W_ehh); g_b_eh = np.zeros_like(b_eh)
    g_W_dxh = np.zeros_like(W_dxh); g_W_dhh = np.zeros_like(W_dhh); g_b_dh = np.zeros_like(b_dh)
    g_W_hy  = np.zeros_like(W_hy);  g_b_y   = np.zeros_like(b_y)

    # Decoder backprop through time
    g_h = np.zeros(H, dtype=np.float32)  # gradient wrt decoder h at time t
    g_prev_xy = np.zeros((MAX_ACTORS, 2), dtype=np.float32)  # not used for loss (no input grad needed unless using scheduled sampling)

    h_eT = h_list_e[-1]
    h_d_list = [h_eT]  # will rebuild by re-forward within bptt (lightweight), or cache states if you prefer

    # Recompute decoder states to store hidden list for proper BPTT
    h_tmp = h_eT
    H_dec = []
    for t in range(T_out):
        prev_xy_flat = dec_inputs[t]
        z = W_dxh @ prev_xy_flat + W_dhh @ h_tmp + b_dh
        h_tmp = np.tanh(z)
        H_dec.append(h_tmp)
    # Now H_dec[t] is h_t

    # Gradient wrt outputs first
    for t in reversed(range(T_out)):
        y_flat = (Y_pred[t]).reshape(-1)      # (F_out,)
        y_true_flat = (Y_true[t]).reshape(-1) # (F_out,)
        m_t = np.repeat(mask[t], 2)           # actor mask repeated for x,y

        g_y = (y_flat - y_true_flat) * m_t    # (F_out,)

        # Output layer grads
        h_t = H_dec[t]
        g_W_hy += np.outer(g_y, h_t)
        g_b_y  += g_y

        # Backprop to decoder hidden
        g_h_t = W_hy.T @ g_y + g_h  # accumulate from next time step
        # Backprop through tanh
        g_z   = g_h_t * (1.0 - h_t*h_t)

        # Decoder param grads
        prev_xy_flat = dec_inputs[t]
        h_prev = h_eT if t==0 else H_dec[t-1]

        g_W_dxh += np.outer(g_z, prev_xy_flat)
        g_W_dhh += np.outer(g_z, h_prev)
        g_b_dh  += g_z

        # Propagate to previous hidden
        g_h = W_dhh.T @ g_z

        # (Optional) could propagate to prev_xy_flat if doing scheduled sampling loss on inputs

    # Encoder BPTT only through the last hidden connecting to decoder (like vanilla seq2seq)
    # Optionally, you can backprop into encoder through h_eT = h_list_e[-1]
    # Here we include it:
    g_h_e = g_h  # gradient arriving at encoder's final hidden
    # Re-run encoder to have all h states (we already have them)
    for t in reversed(range(enc_in.shape[0])):
        h_t = h_list_e[t+1]
        h_prev = h_list_e[t]
        x_t = enc_in[t]
        g_z = g_h_e * (1.0 - h_t*h_t)
        g_W_exh += np.outer(g_z, x_t)
        g_W_ehh += np.outer(g_z, h_prev)
        g_b_eh  += g_z
        g_h_e    = W_ehh.T @ g_z

    # ---------- Clip & SGD ----------
    def clip_norm_(arrs, max_norm=CLIP_NORM):
        total = 0.0
        for a in arrs: total += float(np.sum(a*a))
        norm = (total**0.5) + 1e-12
        if norm > max_norm:
            scale = max_norm / norm
            for a in arrs: a *= scale

    grads = [g_W_exh, g_W_ehh, g_b_eh, g_W_dxh, g_W_dhh, g_b_dh, g_W_hy, g_b_y]
    clip_norm_(grads, CLIP_NORM)

    W_exh -= LR * g_W_exh; W_ehh -= LR * g_W_ehh; b_eh -= LR * g_b_eh
    W_dxh -= LR * g_W_dxh; W_dhh -= LR * g_W_dhh; b_dh -= LR * g_b_dh
    W_hy  -= LR * g_W_hy;  b_y  -= LR * g_b_y

    return float(loss)


# %% [code] {"execution":{"iopub.status.busy":"2025-11-09T04:06:28.216285Z","iopub.execute_input":"2025-11-09T04:06:28.216617Z","iopub.status.idle":"2025-11-09T04:09:05.004320Z","shell.execute_reply.started":"2025-11-09T04:06:28.216588Z","shell.execute_reply":"2025-11-09T04:09:05.003412Z"}}
# Example training loop (single-sample SGD over plays).
# You can add shuffling, batching by similar T_out lengths, etc.

EPOCHS = 5
for ep in range(1, EPOCHS+1):
    total = 0.0
    for ex in examples:
        total += train_one_example(ex)
    print(f"Epoch {ep:02d} | mean loss per play: {total/len(examples):.6f}")


# %% [code] {"execution":{"iopub.status.busy":"2025-11-09T04:39:56.608034Z","iopub.execute_input":"2025-11-09T04:39:56.608869Z","iopub.status.idle":"2025-11-09T04:39:56.628322Z","shell.execute_reply.started":"2025-11-09T04:39:56.608838Z","shell.execute_reply":"2025-11-09T04:39:56.627314Z"}}
import numpy as np
import pandas as pd

def build_roster_from_test(df_in_play: pd.DataFrame, test_rows_play: pd.DataFrame, max_actors: int) -> list[int]:
    """
    Build roster from the set of nfl_id that the evaluator asks us to predict for this play.
    Prioritize targeted receiver first (if we can identify it from inputs), then others
    in the order they appear in test_rows_play.
    """
    out_ids = test_rows_play['nfl_id'].dropna().astype(int).unique().tolist()

    trg_list = (
        df_in_play.loc[df_in_play['player_role'].astype(str).str.lower().eq('targeted receiver'),
                       'nfl_id'].dropna().astype(int).unique().tolist()
        if 'player_role' in df_in_play.columns else []
    )
    trg_id = trg_list[0] if trg_list else None

    roster = []
    if trg_id is not None and trg_id in out_ids:
        roster.append(trg_id)
    for nid in out_ids:
        if nid not in roster:
            roster.append(nid)

    roster = roster[:max_actors]
    if len(roster) < max_actors:
        roster += [0] * (max_actors - len(roster))
    return roster  # length == max_actors


def make_encoder_for_play(df_in_play: pd.DataFrame,
                          roster: list[int],
                          actor_feats: list[str],
                          window: int,
                          max_actors: int,
                          F_actor: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    From pre-throw df_in_play, build:
      enc_flat   : (WINDOW, max_actors*F_actor) z-scored features
      dec_init_xy: (max_actors, 2) last pre-throw absolute positions
      actor_mask : (max_actors,) 1.0 for real, 0.0 for PAD
    Assumes ensure_left_to_right / add_velocities / add_rel_ball + zscore are available.
    """
    # Sort & group within the play
    dfp = df_in_play.sort_values(['nfl_id','frame_id'])
    group = dfp.groupby('nfl_id', sort=False)

    enc_stack = []
    last_known_xy = []
    actor_mask = []

    for nid in roster:
        if nid == 0 or nid not in group.groups:
            enc_stack.append(np.zeros((window, F_actor), dtype=np.float32))
            last_known_xy.append(np.zeros((2,), dtype=np.float32))
            actor_mask.append(0.0)
            continue

        gdf = group.get_group(nid).sort_values('frame_id')
        tail = gdf.tail(window)
        feat = tail[actor_feats].to_numpy(dtype=np.float32)

        if len(tail) < window:
            pad = np.zeros((window - len(tail), F_actor), dtype=np.float32)
            enc = np.vstack([pad, zscore(feat)])
        else:
            enc = zscore(feat)

        xy = tail[['x','y']].to_numpy(dtype=np.float32)[-1]

        enc_stack.append(enc)
        last_known_xy.append(xy)
        actor_mask.append(1.0)

    enc_tensor = np.stack(enc_stack, axis=1)  # (WINDOW, max_actors, F_actor)
    enc_flat   = enc_tensor.reshape(window, max_actors * F_actor).astype(np.float32)
    dec_init_xy = np.stack(last_known_xy, axis=0).astype(np.float32)  # (max_actors, 2)
    actor_mask  = np.asarray(actor_mask, dtype=np.float32)
    return enc_flat, dec_init_xy, actor_mask


def predict_play_api(df_in_play_raw: pd.DataFrame,
                     test_rows_play: pd.DataFrame,
                     *,
                     field_length: float,
                     actor_feats: list[str],
                     window: int,
                     max_actors: int) -> pd.DataFrame:
    """
    Main API hook for ONE PLAY. Returns a DataFrame with columns:
      game_id, play_id, nfl_id, frame_id, x, y
    It:
      - preprocesses the pre-throw play inputs to match training (orientation, vels, rel_ball, zscore)
      - builds an encoder window + decoder init for the roster requested in test_rows_play
      - unrolls exactly max(frame_id) steps
      - gathers only the rows requested by test_rows_play
    Uses your global model params and seq2seq_forward().
    """
    assert {'game_id','play_id','nfl_id','frame_id'}.issubset(test_rows_play.columns)

    # 1) Preprocess to match training
    dfp = df_in_play_raw.copy()
    dfp = ensure_left_to_right(dfp, field_length=field_length)
    dfp = add_velocities(dfp)
    dfp = add_rel_ball(dfp)  # no-op if columns missing

    # 2) Build roster from test rows
    roster = build_roster_from_test(dfp, test_rows_play, max_actors=max_actors)

    # 3) Encoder & decoder init
    F_actor = len(actor_feats)
    enc_flat, dec_init_xy, actor_mask = make_encoder_for_play(
        dfp, roster, actor_feats, window, max_actors, F_actor
    )

    # 4) Decide T_out from requested frame_ids (the evaluator tells you which frames)
    T_out = int(test_rows_play['frame_id'].max())

    # 5) Rollout with your trained seq2seq
    _, _, Y_pred, _ = seq2seq_forward(enc_flat, dec_init_xy, T_out)  # (T_out, max_actors, 2)

    # 6) Gather predictions for exactly the requested (nfl_id, frame_id)
    #    (frame_id is 1-based in the problem spec)
    rows = []
    g = int(test_rows_play.game_id.iloc[0]); p = int(test_rows_play.play_id.iloc[0])
    # map roster nfl_id -> actor index
    actor_pos = {nid: i for i, nid in enumerate(roster) if nid != 0}

    for r in test_rows_play.itertuples(index=False):
        nid = int(r.nfl_id); f_id = int(r.frame_id)
        a = actor_pos.get(nid, None)
        if a is None or f_id < 1 or f_id > T_out:
            # If an unexpected actor shows up, emit something safe (e.g., last known)
            # but ideally your roster contains all requested ids.
            x, y = float(dec_init_xy[0,0]), float(dec_init_xy[0,1])  # fallback
        else:
            x = float(Y_pred[f_id-1, a, 0])
            y = float(Y_pred[f_id-1, a, 1])
        rows.append({"game_id": g, "play_id": p, "nfl_id": nid, "frame_id": f_id, "x": x, "y": y})

    return pd.DataFrame(rows, columns=["game_id","play_id","nfl_id","frame_id","x","y"])


# %% [code] {"execution":{"iopub.status.busy":"2025-11-09T04:42:49.536347Z","iopub.execute_input":"2025-11-09T04:42:49.537069Z","iopub.status.idle":"2025-11-09T04:42:49.544922Z","shell.execute_reply.started":"2025-11-09T04:42:49.537037Z","shell.execute_reply":"2025-11-09T04:42:49.543762Z"}}
def build_submission_offline(test_input_df: pd.DataFrame,
                             test_df: pd.DataFrame,
                             *,
                             field_length: float,
                             actor_feats: list[str],
                             window: int,
                             max_actors: int) -> pd.DataFrame:
    """
    Groups by (game_id, play_id), calls predict_play_api per play, and concatenates.
    Returns a DataFrame with columns required for submission: game_id, play_id, nfl_id, frame_id, x, y
    """
    preds = []
    # group the "inputs at prediction time" by play (these are the pre-throw frames for that play)
    g_input = test_input_df.groupby(['game_id','play_id'], sort=False)
    for (g,p), test_rows_play in test_df.groupby(['game_id','play_id'], sort=False):
        # defensive: get the pre-throw rows for this play
        if (g,p) in g_input.groups:
            df_in_play = g_input.get_group((g,p))
        else:
            # If test_input_df is absent for a play (shouldn't happen with provided API), fallback empty
            df_in_play = pd.DataFrame(columns=test_input_df.columns)

        df_pred = predict_play_api(
            df_in_play_raw=df_in_play,
            test_rows_play=test_rows_play,
            field_length=field_length,
            actor_feats=actor_feats,
            window=window,
            max_actors=max_actors
        )
        preds.append(df_pred)

    if not preds:
        return pd.DataFrame(columns=["game_id","play_id","nfl_id","frame_id","x","y"])

    subm = pd.concat(preds, ignore_index=True)
    subm = subm.sort_values(['game_id','play_id','nfl_id','frame_id']).reset_index(drop=True)
    return subm

# --- BUILD SUBMISSION CSV ---

# 0) Ensure your model is TRAINED in this session (weights & scalers in memory).
#    If you saved them earlier, load them here before predicting.

# 1) Load mock test files (these are in the comp bundle locally; the live evaluator uses an API)
# Path("/Users/David/CS/hobbies/sports/football/kaggle_prediction/train")
test_input_df = pd.read_csv("/Users/David/CS/hobbies/sports/football/kaggle_prediction/test_input.csv")
test_df       = pd.read_csv("/Users/David/CS/hobbies/sports/football/kaggle_prediction/test.csv")

# 2) Use the SAME features as in training
actor_feats = ['x','y','vx','vy']
if INCLUDE_BALL and {'r_ball_x','r_ball_y'}.issubset(df_in_prep.columns):
    actor_feats += ['r_ball_x','r_ball_y']

# 3) Build predictions for all plays in test_df
submission = build_submission_offline(
    test_input_df=test_input_df,
    test_df=test_df,
    field_length=FIELD_LENGTH,
    actor_feats=actor_feats,
    window=WINDOW,
    max_actors=MAX_ACTORS
)

# 4) Hard checks (catch common Kaggle “system error” causes)
assert list(submission.columns) == ["game_id","play_id","nfl_id","frame_id","x","y"]
for c in ["game_id","play_id","nfl_id","frame_id"]:
    submission[c] = submission[c].astype("int64")
submission["x"] = submission["x"].astype("float64")
submission["y"] = submission["y"].astype("float64")

# No NaNs, no duplicates, row count matches expected
assert submission[["x","y"]].notna().all().all(), "Found NaNs in x/y!"
submission = submission.sort_values(["game_id","play_id","nfl_id","frame_id"]).reset_index(drop=True)
dups = submission.duplicated(["game_id","play_id","nfl_id","frame_id"]).sum()
assert dups == 0, f"Duplicate key rows found: {dups}"
exp_rows = len(test_df)
assert len(submission) == exp_rows, f"Row count mismatch: got {len(submission)}, expected {exp_rows}"

# (Optional) clamp to reasonable field bounds to avoid explosions
submission["x"] = submission["x"].clip(-10, 130)
submission["y"] = submission["y"].clip(-10, 65)

# 5) Save exactly as required
submission.to_csv("submission.csv", index=False, float_format="%.6f", encoding="utf-8")

print("Wrote submission.csv with shape:", submission.shape)
print(submission.head())

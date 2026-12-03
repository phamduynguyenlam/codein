import math

import torch
from torch import nn
from torch.distributions import Categorical

from agents.base import BaseAgent, TsAttnBlock
from agents.critic import InitCritic
from agents.offspring_critic import OffspringCritic
from agents.dueling_q import DuelingQDecoder
from agents.parent_policy import make_parent_policy
from parent_config import DEFAULT_RADII, resolve_parent_config


def _masked_mean(embeddings, mask):
    valid = mask.unsqueeze(-1)
    return embeddings.masked_fill(~valid, 0.0).sum(dim=-2) / valid.sum(dim=-2).clamp_min(1)


def _attention_mask(mask):
    # Give fully padded rows a dummy key. Pooling still uses the original mask.
    first = torch.arange(mask.size(-1), device=mask.device) == 0
    return mask | (~mask.any(dim=-1, keepdim=True) & first)


class _ConstraintEncoder(nn.Module):
    def __init__(self, hidden_dim, dropout, input_dim=2):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.attention = TsAttnBlock(hidden_dim, n_heads=1, ff_dim=hidden_dim, dropout=dropout)
        self.hidden_dim = hidden_dim

    def forward(self, features, mask):
        batch_size, population_size, n_constraints, _ = features.shape
        if n_constraints == 0 or population_size == 0:
            return features.new_zeros((batch_size, population_size, self.hidden_dim))

        valid = mask.reshape(batch_size * population_size, n_constraints)
        tokens = self.embedding(features.flatten(0, 1))
        tokens = self.attention(tokens, key_padding_mask=~_attention_mask(valid))
        return _masked_mean(tokens, valid).reshape(batch_size, population_size, self.hidden_dim)


class CodeIn(BaseAgent):
    """Neural Hierarchical Infill Sampling with seed grading and infill Q-values."""

    def __init__(self, hidden_dim=128, n_heads=8, ff_dim=256, dropout=0.0, parent_kind="grade", parent_radii=None, parent_min=None, offspring_size=40):
        config = resolve_parent_config(dict(parent_kind=parent_kind, parent_radii=parent_radii, parent_min=parent_min, offspring_size=offspring_size), training=False)
        parent_radii, parent_min = config["parent_radii"], config["parent_min"]
        super().__init__(hidden_dim, n_heads, ff_dim, dropout)
        self.archive_attention = TsAttnBlock(hidden_dim, n_heads, ff_dim, dropout)
        self.offspring_attention = TsAttnBlock(hidden_dim, n_heads, ff_dim, dropout)
        self.constraint_encoder = _ConstraintEncoder(hidden_dim, dropout, input_dim=3)
        self.archive_fusion = self._fusion_mlp(hidden_dim)
        self.offspring_fusion = self._fusion_mlp(hidden_dim)
        self.parent_kind = parent_kind
        self.offspring_size = int(offspring_size)
        self.parent_policy = make_parent_policy(parent_kind, hidden_dim, parent_radii or DEFAULT_RADII, parent_min or 2)
        self.critic = InitCritic(hidden_dim)
        self.q_decoder = DuelingQDecoder(hidden_dim, aux_dim=2, dropout=dropout, logit_scale=1.0)
        self.offspring_critic = OffspringCritic(hidden_dim)

    @staticmethod
    def _fusion_mlp(hidden_dim):
        return nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    @staticmethod
    def _objective_embeddings(features, encoder, objective_attention, dim_mask, population_mask):
        batch_size, n_obj, _, population_size, hidden_dim = features.shape
        if population_size == 0:
            return features.new_zeros((batch_size, 0, hidden_dim))
        encoded = encoder(
            features,
            dim_mask=_attention_mask(dim_mask),
            individual_mask=_attention_mask(population_mask),
        )
        encoded = encoded.masked_fill(~dim_mask.any(dim=1).view(-1, 1, 1, 1), 0.0)
        tokens = encoded.transpose(1, 2).reshape(batch_size * population_size, n_obj, hidden_dim)
        tokens = objective_attention(tokens)
        return tokens.mean(dim=1).reshape(batch_size, population_size, hidden_dim)

    @staticmethod
    def _constraint_vector(value, name, shape, device, dtype):
        vector = torch.as_tensor(value, device=device, dtype=dtype)
        if vector.shape == shape[1:]:
            vector = vector.unsqueeze(0).expand(shape)
        if vector.shape != shape:
            raise ValueError(f"{name} must have shape {shape[1:]} or {shape}, got {tuple(vector.shape)}.")
        return vector

    def _constraint_embedding(self, g, scale, population_mask, reference, std=None, constraint_mask=None):
        batch_size, population_size = population_mask.shape
        if g is None:
            return reference.new_zeros((batch_size, population_size, self.hidden_dim))
        g = self._ensure_batch(torch.as_tensor(g, device=reference.device, dtype=reference.dtype))
        if g.ndim != 3 or g.shape[:2] != population_mask.shape:
            raise ValueError("Constraint values must be [B, N, J] or [N, J] for the corresponding population.")
        if g.size(-1) == 0:
            return reference.new_zeros((batch_size, population_size, self.hidden_dim))
        if scale is None:
            raise ValueError("constraint_scale is required for nonempty constraint inputs.")
        shape = (batch_size, g.size(-1))
        scale = self._constraint_vector(scale, "constraint_scale", shape, g.device, g.dtype)
        valid = torch.ones(shape, dtype=torch.bool, device=g.device)
        if constraint_mask is not None:
            valid = self._constraint_vector(constraint_mask, "constraint_mask", shape, g.device, torch.bool)
        scale = scale.masked_fill(~valid | (scale == 0), 1.0).unsqueeze(1)
        mask = population_mask.unsqueeze(-1) & valid.unsqueeze(1)
        normalized = g.masked_fill(~mask, 0.0) / scale
        violation = normalized.clamp_min(0.0)
        if std is None:
            features = (normalized, violation, (normalized <= 0).to(g.dtype))
        else:
            std = self._ensure_batch(torch.as_tensor(std, device=g.device, dtype=g.dtype))
            if std.shape != g.shape:
                raise ValueError("Constraint means and standard deviations must have the same shape.")
            features = (normalized, std.masked_fill(~mask, 0.0) / scale, violation)
        return self.constraint_encoder(torch.stack(features, dim=-1), mask)

    def encode_archive(self, x_true, y_true, progress, lower_bound, upper_bound, seed_count,
                       g_true=None, constraint_scale=None, archive_mask=None, constraint_mask=None):
        x_true, y_true = self._ensure_batch(x_true), self._ensure_batch(y_true)
        # The archive encoder sees the same information before and after pool generation.
        features, _, dim_mask, mask, _ = self._prepare_inputs(
            x_true, y_true, x_true[:, :0], y_true[:, :0], y_true[:, :0],
            lower_bound, upper_bound, archive_mask=archive_mask, mask_objective_extrema=True,
        )
        objectives = self._objective_embeddings(
            self.W_true(features), self.encoder_true, self.archive_attention, dim_mask, mask
        )
        constraints = self._constraint_embedding(
            g_true, constraint_scale, mask, objectives, constraint_mask=constraint_mask
        )
        h_a = self.archive_fusion(torch.cat((objectives, constraints), dim=-1))
        h_a = h_a.masked_fill(~mask.unsqueeze(-1), 0.0)
        h_A = _masked_mean(h_a, mask)
        p = self._prepare_progress(progress, h_A.device, h_A.dtype, h_A.size(0))
        count = torch.as_tensor(seed_count, device=h_A.device, dtype=h_A.dtype)
        k = count.reshape(-1, 1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        return h_a, h_A, torch.cat((p, k), dim=-1), mask

    def load_checkpoint_state_dict(self, state_dict):
        # Explicit migration; only a wholly absent auxiliary critic remains optional.
        if any(key.startswith("init_head.") for key in state_dict):
            if any(key.startswith("parent_policy.") for key in state_dict):
                raise ValueError("Checkpoint mixes legacy and migrated parent head keys.")
            if self.parent_kind != "grade":
                raise ValueError("Legacy grade checkpoint cannot initialize a trained region policy.")
            state_dict = {("parent_policy.head." + key[len("init_head."):] if key.startswith("init_head.") else key): value for key,value in state_dict.items()}
        expected = set(self.state_dict())
        supplied = set(state_dict)
        critic_keys = {name for name in expected if name.startswith("offspring_critic.")}
        missing, unexpected = expected - supplied, supplied - expected
        if missing == critic_keys and not unexpected:
            result = super().load_state_dict(state_dict, strict=False)
            print("Checkpoint has no OffspringCritic parameters. OffspringCritic initialized with new weights.", flush=True)
            return result
        return super().load_state_dict(state_dict, strict=True)

    def offspring_value(self, parent_mask, selected_mask, cycle_step, cycle_length, **archive_state):
        embeddings, archive, budget, archive_mask = self.encode_archive(**archive_state)
        parent_mask = torch.as_tensor(parent_mask, device=embeddings.device, dtype=torch.bool)
        selected_mask = torch.as_tensor(selected_mask, device=embeddings.device, dtype=torch.bool)
        if parent_mask.shape != archive_mask.shape or selected_mask.shape != archive_mask.shape:
            raise ValueError("Parent and selected masks must match archive_mask shape.")
        parents = _masked_mean(embeddings, parent_mask & archive_mask)
        selected = _masked_mean(embeddings, selected_mask & archive_mask)
        return self.offspring_critic(archive, parents, selected, budget[:, :1], cycle_step, cycle_length)

    def init_policy(self, **archive_state):
        h_a, h_A, budget, mask = self.encode_archive(**archive_state)
        if self.parent_kind != "grade":
            raise ValueError("init_policy/choose_seeds compatibility interface supports grade only.")
        logits = self.parent_policy.logits(h_a, h_A, budget)
        return logits, self.critic(torch.cat((h_A, budget), dim=-1)), mask

    def choose_seeds(self, *, sample, seed_count, **archive_state):
        logits, value, mask = self.init_policy(seed_count=seed_count, **archive_state)
        if int(seed_count) < 1 or (mask.sum(dim=1) < int(seed_count)).any():
            raise ValueError("seed_count must be between 1 and the number of valid archive points.")
        distribution = Categorical(logits=logits)
        grades = distribution.sample() if sample else logits.argmax(dim=-1)
        log_probs = distribution.log_prob(grades).masked_fill(~mask, 0.0)
        # Shuffle before a stable sort so all ties at the cutoff are sampled uniformly.
        shuffled = torch.rand_like(logits[..., 0]).argsort(dim=1)
        shuffled_scores = (grades + 1).masked_fill(~mask, 0).gather(1, shuffled)
        order = shuffled_scores.argsort(dim=1, descending=True, stable=True)
        indices = shuffled.gather(1, order[:, :int(seed_count)])
        return indices, grades.masked_fill(~mask, -1) + 1, log_probs, value

    def choose_parents(self, archive_state, decode="sample"):
        if decode not in {"sample", "greedy"}:
            raise ValueError("Parent decode must be sample or greedy.")
        h, h_A, budget, mask = self.encode_archive(**archive_state)
        counts = torch.as_tensor(archive_state["seed_count"]).reshape(-1)
        if len(counts) == 1: counts = counts.expand(h.size(0))
        selection = self.parent_policy.select(
            h, h_A, budget, mask, counts=counts, decode=decode,
            x=self._ensure_batch(archive_state["x_true"]),
            lower=archive_state["lower_bound"], upper=archive_state["upper_bound"],
        )
        selection.value = self.critic(torch.cat((h_A, budget), dim=-1))
        return selection

    def evaluate_parents(self, batch_states, stored_actions):
        h, h_A, budget, mask = self.encode_archive(**batch_states)
        log_prob, entropy = self.parent_policy.evaluate(
            h, h_A, budget, mask, stored_actions,
            x=self._ensure_batch(batch_states["x_true"]),
            lower=batch_states["lower_bound"], upper=batch_states["upper_bound"],
        )
        value = self.critic(torch.cat((h_A, budget), dim=-1))
        return log_prob, value, entropy

    def forward(self, x_true, y_true, x_sur, y_sur, sigma_sur, progress, lower_bound, upper_bound,
                seed_count, archive_mask=None, candidate_mask=None, g_true=None, g_sur_mean=None,
                g_sur_std=None, constraint_scale=None, constraint_mask=None):
        _, h_A, budget_features, archive_mask = self.encode_archive(
            x_true, y_true, progress, lower_bound, upper_bound, seed_count,
            g_true=g_true, constraint_scale=constraint_scale, archive_mask=archive_mask,
            constraint_mask=constraint_mask,
        )
        features, dim_mask, candidate_mask = self._prepare_candidate_inputs(
            x_true, y_true, x_sur, y_sur, sigma_sur, lower_bound, upper_bound,
            archive_mask=archive_mask, candidate_mask=candidate_mask,
        )
        objectives = self._objective_embeddings(
            self.W_surr(features), self.encoder_surr, self.offspring_attention, dim_mask, candidate_mask
        )
        if (g_sur_mean is None) != (g_sur_std is None):
            raise ValueError("Supply offspring constraint means and standard deviations together.")
        constraints = self._constraint_embedding(
            g_sur_mean, constraint_scale, candidate_mask, objectives,
            std=g_sur_std, constraint_mask=constraint_mask,
        )
        offspring = self.offspring_fusion(torch.cat((objectives, constraints), dim=-1))
        archive_context = h_A.unsqueeze(1).expand(-1, offspring.size(1), -1)
        offspring = self.infill_fusion(torch.cat((offspring, archive_context), dim=-1))
        offspring = offspring.masked_fill(~candidate_mask.unsqueeze(-1), 0.0)
        q = self.q_decoder(
            offspring, budget_features.unsqueeze(1).expand(-1, offspring.size(1), -1),
            budget_features, candidate_mask,
        )
        return {"q_values": q, "candidate_mask": candidate_mask}

    @staticmethod
    def choose_candidate(output, *, sample, temperature=0.01):
        q, mask = output["q_values"], output["candidate_mask"]
        if not mask.any(dim=1).all():
            raise ValueError("Each active infill state needs at least one valid candidate.")
        q = q.masked_fill(~mask, -torch.inf)
        if sample:
            if not math.isfinite(temperature) or temperature <= 0:
                raise ValueError("temperature must be finite and positive.")
            return Categorical(logits=(q - q.amax(dim=1, keepdim=True)) / temperature).sample()
        return q.argmax(dim=1)


ARCHIVE_INPUTS = ("x_true", "y_true", "g_true", "constraint_scale", "progress", "seed_count",
                  "lower_bound", "upper_bound")
OFFSPRING_INPUTS = ("x_sur", "y_sur", "sigma_sur", "g_sur_mean", "g_sur_std")


def tensor_policy_state(state, device, *, include_offspring=False):
    keys = ARCHIVE_INPUTS + OFFSPRING_INPUTS if include_offspring else ARCHIVE_INPUTS
    return {key: torch.as_tensor(state[key], device=device, dtype=torch.float32) for key in keys}

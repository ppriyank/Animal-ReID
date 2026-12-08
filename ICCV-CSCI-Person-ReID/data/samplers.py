import copy
import math
import random
import numpy as np
from torch import distributed as dist
from collections import defaultdict
from torch.utils.data.sampler import Sampler


class RandomIdentitySampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.

    Args:
        data_source (Dataset): dataset to sample from.
        num_instances (int): number of instances per identity.
    """
    def __init__(self, data_source, num_instances=4):
        self.data_source = data_source
        self.num_instances = num_instances
        self.index_dic = defaultdict(list)
        for index, (_, pid, _, _) in enumerate(data_source):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())
        self.num_identities = len(self.pids)

        # compute number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        list_container = []

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    list_container.append(batch_idxs)
                    batch_idxs = []

        random.shuffle(list_container)

        ret = []
        for batch_idxs in list_container:
            ret.extend(batch_idxs)

        return iter(ret)

    def __len__(self):
        return self.length


class DistributedRandomIdentitySampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.

    Args:
    - data_source (Dataset): dataset to sample from.
    - num_instances (int): number of instances per identity.
    - num_replicas (int, optional): Number of processes participating in
        distributed training. By default, :attr:`world_size` is retrieved from the
        current distributed group.
    - rank (int, optional): Rank of the current process within :attr:`num_replicas`.
        By default, :attr:`rank` is retrieved from the current distributed group.
    - seed (int, optional): random seed used to shuffle the sampler. 
        This number should be identical across all
        processes in the distributed group. Default: ``0``.
    """
    def __init__(self, data_source, num_instances=4, 
                 num_replicas=None, rank=None, seed=0):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                "Invalid rank {}, rank should be in the interval"
                " [0, {}]".format(rank, num_replicas - 1))
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

        self.data_source = data_source
        self.num_instances = num_instances
        self.index_dic = defaultdict(list)
        # for index, (_, pid, _, _) in enumerate(data_source):
        for index, (_, pid, _, _,_) in enumerate(data_source):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())
        self.num_identities = len(self.pids)

        # compute number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances
        assert self.length % self.num_instances == 0

        if self.length // self.num_instances % self.num_replicas != 0: 
            self.num_samples = math.ceil((self.length // self.num_instances - self.num_replicas) / self.num_replicas) * self.num_instances
        else:
            self.num_samples = math.ceil(self.length / self.num_replicas) 
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        # deterministically shuffle based on epoch and seed
        random.seed(self.seed + self.epoch)
        np.random.seed(self.seed + self.epoch)

        list_container = []
        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    list_container.append(batch_idxs)
                    batch_idxs = []
        random.shuffle(list_container)

        # remove tail of data to make it evenly divisible.
        list_container = list_container[:self.total_size//self.num_instances]
        assert len(list_container) == self.total_size//self.num_instances

        # subsample
        list_container = list_container[self.rank:self.total_size//self.num_instances:self.num_replicas]
        assert len(list_container) == self.num_samples//self.num_instances

        ret = []
        for batch_idxs in list_container:
            ret.extend(batch_idxs)

        return iter(ret)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        """
        Sets the epoch for this sampler. This ensures all replicas
        use a different random ordering for each epoch. Otherwise, the next iteration of this
        sampler will yield the same ordering.

        Args:
            epoch (int): Epoch number.
        """
        self.epoch = epoch


class DistributedInferenceSampler(Sampler):
    """
    refer to: https://github.com/huggingface/transformers/blob/447808c85f0e6d6b0aeeb07214942bf1e578f9d2/src/transformers/trainer_pt_utils.py

    Distributed Sampler that subsamples indicies sequentially,
    making it easier to collate all results at the end.
    Even though we only use this sampler for eval and predict (no training),
    which means that the model params won't have to be synced (i.e. will not hang
    for synchronization even if varied number of forward passes), we still add extra
    samples to the sampler to make it evenly divisible (like in `DistributedSampler`)
    to make it easy to `gather` or `reduce` resulting tensors at the end of the loop.
    """
    def __init__(self, dataset, rank=None, num_replicas=None):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        # add extra samples to make it evenly divisible
        indices += [indices[-1]] * (self.total_size - len(indices))
        # subsample
        indices = indices[self.rank * self.num_samples : (self.rank + 1) * self.num_samples]
        return iter(indices)

    def __len__(self):
        return self.num_samples



class DistributedRandomIdentitySampler_Briar(DistributedRandomIdentitySampler):
    def __init__(self, data_source, num_instances=4, 
                 num_replicas=None, rank=None, seed=0):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                "Invalid rank {}, rank should be in the interval"
                " [0, {}]".format(rank, num_replicas - 1))
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

        self.num_instances = num_instances
        self.index_dic = defaultdict(list)
        
        for index in range(len(data_source)):
            pid = data_source.iloc[index].id
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())
        self.num_identities = len(self.pids)

        # compute number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances
        assert self.length % self.num_instances == 0

        if self.length // self.num_instances % self.num_replicas != 0: 
            self.num_samples = math.ceil((self.length // self.num_instances - self.num_replicas) / self.num_replicas) * self.num_instances
        else:
            self.num_samples = math.ceil(self.length / self.num_replicas) 
        self.total_size = self.num_samples * self.num_replicas



class DistributedRandomIdentitySampler_Percent(DistributedRandomIdentitySampler):
    def __init__(self, data_source, percent=100, **kwargs):
        super().__init__(data_source, **kwargs)
        self.percent = percent
        
        # self.num_instances
        # self.num_replicas
        # self.num_identities
        # self.num_samples
        # self.total_size

        # compute number of examples in an epoch
        self.length = 0
        
        selected_pid = sorted(self.pids, key = lambda pid: len(self.index_dic[pid]))
        selected_pid=  selected_pid[: int(self.num_identities * self.percent / 100 )]
        
        for pid in selected_pid:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances
        assert self.length % self.num_instances == 0

        
        if self.length // self.num_instances % self.num_replicas != 0: 
            self.num_samples = math.ceil((self.length // self.num_instances - self.num_replicas) / self.num_replicas) * self.num_instances
        else:
            self.num_samples = math.ceil(self.length / self.num_replicas) 
        self.total_size = self.num_samples * self.num_replicas
        self.__iter__()

        
    def __iter__(self):
        # deterministically shuffle based on epoch and seed
        random.seed(self.seed + self.epoch)
        np.random.seed(self.seed + self.epoch)

        
        list_container = []
        for pid in random.sample(self.pids,  int(self.num_identities * self.percent / 100 )   ):
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    list_container.append(batch_idxs)
                    batch_idxs = []
        random.shuffle(list_container)

        # remove tail of data to make it evenly divisible.
        list_container = list_container[:self.total_size//self.num_instances]
        assert len(list_container) == self.total_size//self.num_instances

        # subsample
        list_container = list_container[self.rank:self.total_size//self.num_instances:self.num_replicas]
        assert len(list_container) == self.num_samples//self.num_instances

        ret = []
        for batch_idxs in list_container:
            ret.extend(batch_idxs)

        return iter(ret)

    


class DistributedPartIdentitySampler(Sampler):
    """P x K identity sampler whose every batch covers all body parts (Animal_Parts).

    Each batch of `batch_size` (B, per rank: the DataLoader's batch_size) holds B / K distinct pids with
    K = num_instances images each, as DistributedRandomIdentitySampler, and in addition, for every part in
    `parts`, at least one image where the part is visible (a non-empty entry in the sample's parts dict,
    data_source[i][4]). It aims for `min_per_part` such images per part; that target is met unless the
    eligible pids have too few images with the part (e.g. small pids). Rare parts (Wings: 200 of 4274 pids)
    would otherwise be missing from most random P x K batches.

    Batch construction, per batch:
      1. parts in order of rarity (fewest pids showing it): while the batch has fewer than min_per_part
         images showing the part, add an unused K-chunk containing it (from this epoch's chunks); when those
         run out or all clash with pids already in the batch, build a fresh chunk from a random pid showing
         the part, filled first with its images that show it.
      2. fill the remaining B / K - (chunks so far) slots with unused random chunks (pids not in the batch);
         when the epoch's chunks run out a new shuffled pass of chunks is made.
    Chunks are made as in DistributedRandomIdentitySampler: each pid's images shuffled and cut into
    K-chunks (remainder dropped); a pid with fewer than K images is drawn K times with replacement.

    Epoch length: as many batches as the chunks of one pass fill (n_chunks // (B / K)), cut down to a multiple
    of num_replicas, so every rank gets the same number of full batches. All ranks build the same batch list
    from (seed, epoch) with a local RNG (no global random state touched); rank r takes batches r, r + R, ...
    Yields flat indices, B per batch: use with DataLoader(batch_size=B, drop_last=True) (or
    batch_size = a divisor of B). Call set_epoch(epoch) every epoch.

    Args:
        data_source: list of (img_path, pid, camid, clothes_id, parts) (Animal_Parts.train)
        parts: part names to cover (cfg.DATA.PARTS; duplicates dropped)
        batch_size: images per batch per rank (B), a multiple of num_instances and of len(parts)
            (K = 4, 6 parts: 48, 60, 72, 96, ...)
        num_instances: images per pid (K)
        min_per_part: target number of images showing each part per batch (>= 1)
        num_replicas, rank, seed: as DistributedRandomIdentitySampler
        max_scan: how many queued chunks to look through for one that fits before building a fresh one
    """

    def __init__(self, data_source, parts, batch_size=72, num_instances=4, min_per_part=4,
                 num_replicas=None, rank=None, seed=0, max_scan=64):
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if not 0 <= rank < num_replicas:
            raise ValueError(f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]")
        if num_instances < 1 or batch_size < num_instances or batch_size % num_instances != 0:
            raise ValueError(f"batch_size ({batch_size}) must be a positive multiple of num_instances ({num_instances})")
        if min_per_part < 1:
            raise ValueError(f"min_per_part must be >= 1, got {min_per_part}")
        self.num_replicas, self.rank, self.seed, self.epoch = num_replicas, rank, seed, 0
        self.batch_size, self.num_instances = batch_size, num_instances
        self.chunks_per_batch = batch_size // num_instances
        self.min_per_part = min_per_part
        self.max_scan = max(1, max_scan)

        self.parts = list(dict.fromkeys(parts))
        if not self.parts:
            raise ValueError("parts is empty")
        if len(self.parts) > self.chunks_per_batch:
            # each part may need its own chunk: one per part must fit in a batch
            raise ValueError(f"{len(self.parts)} parts need at least {len(self.parts)} pids per batch, "
                             f"but batch_size / num_instances = {self.chunks_per_batch}")

        self.index_dic = defaultdict(list)
        vis = np.zeros((len(data_source), len(self.parts)), dtype=bool)
        for index, item in enumerate(data_source):
            pid, sample_parts = item[1], item[4]
            self.index_dic[pid].append(index)
            for j, name in enumerate(self.parts):
                vis[index, j] = bool(sample_parts.get(name)) if sample_parts else False
        self.vis = vis                                                       # (N, P) part visible
        self.pids = list(self.index_dic.keys())
        if len(self.pids) < self.chunks_per_batch:
            raise ValueError(f"{len(self.pids)} pids, fewer than the {self.chunks_per_batch} distinct pids a batch needs")

        # per part: pids with at least one image showing it, and those images per pid
        self.part_pids, self.part_idxs = [], []
        for j, name in enumerate(self.parts):
            per_pid = {pid: [i for i in idxs if vis[i, j]] for pid, idxs in self.index_dic.items()}
            per_pid = {pid: v for pid, v in per_pid.items() if v}
            if not per_pid:
                raise ValueError(f"part '{name}' is not visible in any sample: no batch can cover it")
            self.part_pids.append(list(per_pid.keys()))
            self.part_idxs.append(per_pid)
        # rarest part first
        self.part_order = sorted(range(len(self.parts)), key=lambda j: len(self.part_pids[j]))

        n_chunks = sum(max(len(idxs), num_instances) // num_instances for idxs in self.index_dic.values())
        self.num_batches = (n_chunks // self.chunks_per_batch) // num_replicas * num_replicas
        if self.num_batches == 0:
            raise ValueError(f"{n_chunks} chunks of {num_instances} fill fewer than one batch per rank "
                             f"({self.chunks_per_batch} chunks x {num_replicas} ranks)")
        self.num_samples = self.num_batches // num_replicas * batch_size

    # ---- chunks ---------------------------------------------------------------------------------------
    def _make_pass(self, rng):
        """One shuffled pass of K-chunks over every pid: list of (pid, [indices])."""
        K, chunks = self.num_instances, []
        for pid in self.pids:
            idxs = self.index_dic[pid]
            if len(idxs) < K:
                idxs = rng.choice(idxs, size=K, replace=True).tolist()
            else:
                idxs = rng.permutation(idxs).tolist()
            chunks.extend((pid, idxs[s:s + K]) for s in range(0, len(idxs) - K + 1, K))
        order = rng.permutation(len(chunks))
        return [chunks[o] for o in order]

    def _fresh_chunk(self, rng, pid, j=None):
        """K images of pid; with part j, its images showing j first (shuffled), the rest random."""
        K, idxs = self.num_instances, self.index_dic[pid]
        first = [] if j is None else rng.permutation(self.part_idxs[j][pid]).tolist()[:K]
        taken = set(first)
        rest = [i for i in idxs if i not in taken]
        need = K - len(first)
        if len(rest) >= need:
            fill = rng.permutation(rest).tolist()[:need] if need else []
        else:   # too few other images: pad with replacement from all of the pid's images
            fill = rest + rng.choice(idxs, size=need - len(rest), replace=True).tolist()
        return (pid, [int(i) for i in first + fill])

    @staticmethod
    def _take(queue, pos, used, in_batch, max_scan, ok=lambda c: True):
        """First chunk id in queue[pos:pos + max_scan] not used, pid not in the batch, ok(c). Advances pos past
        used entries. Returns (chunk id or None, new pos)."""
        while pos < len(queue) and used[queue[pos]]:
            pos += 1
        for q in range(pos, min(len(queue), pos + max_scan)):
            c = queue[q]
            if not used[c] and ok(c):
                return c, pos
        return None, pos

    # ---- epoch --------------------------------------------------------------------------------------
    def _build_batches(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        chunks = self._make_pass(rng)                                       # (pid, idxs)
        used = [False] * len(chunks)
        main_q, main_pos = list(range(len(chunks))), 0
        # per part: queue of this pass's chunk ids that contain the part
        counts = [self.vis[idxs].sum(0) for _, idxs in chunks]               # (P,) per chunk
        part_q = [[c for c in range(len(chunks)) if counts[c][j] > 0] for j in range(len(self.parts))]
        part_pos = [0] * len(self.parts)

        def add(chunk):
            chunks.append(chunk); used.append(True); counts.append(self.vis[chunk[1]].sum(0))
            return len(chunks) - 1

        batches = []
        for _ in range(self.num_batches):
            batch, pids, have = [], set(), np.zeros(len(self.parts), dtype=np.int64)
            free = lambda c: chunks[c][0] not in pids

            def put(c):
                used[c] = True
                batch.append(c); pids.add(chunks[c][0])
                have[:] += counts[c]

            # 1. cover the parts, rarest first. Budget: every part still to cover keeps one free slot.
            for rank_j, j in enumerate(self.part_order):
                while have[j] < self.min_per_part:
                    slots_left = self.chunks_per_batch - len(batch)
                    still_missing = sum(have[k] == 0 for k in self.part_order[rank_j + 1:])
                    if slots_left - still_missing <= 0 or (have[j] > 0 and slots_left - still_missing <= 1):
                        break                    # keep room for the parts not yet covered at all
                    c, part_pos[j] = self._take(part_q[j], part_pos[j], used, pids, self.max_scan, free)
                    if c is None:
                        cand = [p for p in self.part_pids[j] if p not in pids]
                        if not cand:
                            break
                        c = add(self._fresh_chunk(rng, cand[rng.integers(len(cand))], j))
                    put(c)
            # 2. fill with random chunks
            while len(batch) < self.chunks_per_batch:
                c, main_pos = self._take(main_q, main_pos, used, pids, self.max_scan, free)
                if c is None and main_pos >= len(main_q):
                    # pass used up: queue a new shuffled pass
                    for ch in self._make_pass(rng):
                        cid = add(ch); used[cid] = False; main_q.append(cid)
                    continue
                if c is None:
                    cand = [p for p in self.pids if p not in pids]
                    c = add(self._fresh_chunk(rng, cand[rng.integers(len(cand))]))
                put(c)
            order = rng.permutation(len(batch))
            batches.append([i for o in order for i in chunks[batch[o]][1]])
        return batches

    def __iter__(self):
        batches = self._build_batches()
        mine = batches[self.rank::self.num_replicas]
        assert len(mine) * self.batch_size == self.num_samples
        return iter([int(i) for b in mine for i in b])

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch

"""Keep small tabular tensors on device; preserve PyTorch DataLoader batch RNG."""
import torch

_OriginalDataLoader = torch.utils.data.DataLoader

class ResidentLoader:
    def __init__(self, dataset, *, batch_size, shuffle, generator, device):
        self.tensors = tuple(t.to(device) for t in dataset.tensors)
        # The same DataLoader/RandomSampler consumes precisely the same generator
        # draws as the original TensorDataset loader, including its base_seed.
        self.indices = _OriginalDataLoader(range(len(dataset)), batch_size=batch_size,
            shuffle=shuffle, generator=generator, collate_fn=list)
        self.device = device

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        for indices in self.indices:
            index = torch.tensor(indices, dtype=torch.long, device=self.device)
            yield tuple(t.index_select(0, index) for t in self.tensors)

def resident_loader(dataset, batch_size, shuffle, generator):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return ResidentLoader(dataset, batch_size=batch_size, shuffle=shuffle,
        generator=generator, device=device)

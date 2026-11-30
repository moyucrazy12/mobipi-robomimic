"""Shared native loader construction with explicit HDF5 worker ownership."""
from torch.utils.data import DataLoader, get_worker_info


def close_hdf5_handles(dataset):
    """Close parent/worker handles, including datasets wrapped by Subset/MetaDataset."""
    if hasattr(dataset, "close_and_delete_hdf5_handle"):
        dataset.close_and_delete_hdf5_handle()
    if hasattr(dataset, "datasets"):
        for child in dataset.datasets:
            close_hdf5_handles(child)
    elif hasattr(dataset, "dataset"):
        close_hdf5_handles(dataset.dataset)


def initialize_data_worker(worker_id):
    """Top-level callable so spawn can pickle it; files reopen lazily in each worker."""
    info = get_worker_info()
    if info is not None:
        close_hdf5_handles(info.dataset)


def make_data_loader(config, dataset, validation=False):
    workers = config.train.num_data_workers
    if validation:
        requested = config.train.get("num_validation_data_workers", None)
        workers = min(workers, 1) if requested is None else requested
    if type(workers) is not int or workers < 0:
        raise ValueError("DataLoader workers must be a nonnegative integer")
    sampler = dataset.get_dataset_sampler()
    kwargs = dict(dataset=dataset, sampler=sampler,
        batch_size=config.train.batch_size, shuffle=(sampler is None),
        num_workers=workers, drop_last=config.train.get("drop_last", True),
        pin_memory=config.train.get("pin_memory", False))
    if workers:
        prefetch = config.train.get("prefetch_factor", 2)
        if type(prefetch) is not int or prefetch < 1:
            raise ValueError("prefetch_factor must be a positive integer")
        kwargs.update(persistent_workers=config.train.get("persistent_workers", False),
                      prefetch_factor=prefetch, worker_init_fn=initialize_data_worker)
        context = config.train.get("multiprocessing_context", None)
        if context is not None:
            kwargs["multiprocessing_context"] = context
        close_hdf5_handles(dataset)
    return DataLoader(**kwargs)

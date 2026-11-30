"""Loader arguments and HDF5 ownership; CPU reads only, no policy or optimizer."""
import os
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from robomimic.config import config_factory
from robomimic.config.config import Config
from robomimic.utils import obs_utils
from robomimic.utils.data_loader import make_data_loader
from robomimic.utils.rby1_relative_dataset import RelativeCartesianSequenceDataset


class ReaderProbe(RelativeCartesianSequenceDataset):
    def __getitem__(self,index):
        result = super().__getitem__(index)
        result['source_index'] = index
        result['reader_pid'] = os.getpid()
        result['handle_pid'] = self._hdf5_file_pid
        result['read_only'] = self.hdf5_file.mode == 'r'
        return result


class DataLoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name)/'data.hdf5'
        obs_utils.initialize_obs_utils_with_obs_specs(dict(obs=dict(low_dim=['p','q'],rgb=['rgb'])))
        n = 64
        with h5py.File(path,'w') as f:
            for i in range(2):
                ep = f.create_group(f'data/demo_{i}'); ep.attrs['num_samples'] = n
                pos = np.c_[np.arange(n)*.001,np.zeros((n,2))].astype(np.float32)
                ep['obs/p'] = pos; ep['obs/q'] = np.tile([1.,0,0,0],(n,1))
                ep['obs/rgb'] = np.tile(np.arange(n,dtype=np.uint8)[:,None,None,None],(1,8,8,3))
                future = pos[np.minimum(np.arange(n)+1,n-1)]
                ep['actions_eef_cmd'] = np.c_[future,np.tile([1.,0,0,0,1,0],(n,1))].astype(np.float32)
                ep['actions_gripper'] = np.where(np.arange(n)[:,None]<32,-1.,1.).astype(np.float32)
            f['mask/train'] = np.array(['demo_0'],dtype='S'); f['mask/valid'] = np.array(['demo_1'],dtype='S')
        def dataset(split):
            return ReaderProbe(hdf5_path=str(path),obs_keys=['p','q','rgb'],
                action_keys=['actions_eef_cmd','actions_gripper'],dataset_keys=[],
                action_config=Config({k:dict(normalization='min_max') for k in ['actions_eef_cmd','actions_gripper']}),
                frame_stack=2,seq_length=15,pad_frame_stack=True,pad_seq_length=True,
                get_pad_mask=True,load_next_obs=False,load_language=False,hdf5_cache_mode='low_dim',
                hdf5_use_swmr=True,filter_by_attribute=split,relative_arm='right',
                relative_observation_keys=['p','q'],relative_quaternion_order='wxyz')
        self.train = dataset('train'); self.valid = dataset('valid')
        self.addCleanup(self.train.close_and_delete_hdf5_handle)
        self.addCleanup(self.valid.close_and_delete_hdf5_handle)
        stats = self.train.get_action_normalization_stats(); self.valid.set_action_normalization_stats(stats)
        self.config = config_factory('diffusion_policy')
        self.config.train.batch_size = 8; self.config.train.num_data_workers = 8
        self.config.train.num_validation_data_workers = 8
        self.config.train.pin_memory = True; self.config.train.persistent_workers = True
        self.config.train.prefetch_factor = 2; self.config.train.multiprocessing_context = 'spawn'
        self.config.train.drop_last = False

    def test_exact_loader_arguments_and_validation_override(self):
        with patch('robomimic.utils.data_loader.DataLoader') as constructor:
            for validation,ds in [(False,self.train),(True,self.valid)]:
                make_data_loader(self.config,ds,validation=validation)
                kw = constructor.call_args.kwargs
                for k,v in dict(num_workers=8,pin_memory=True,persistent_workers=True,prefetch_factor=2,multiprocessing_context='spawn',batch_size=8,drop_last=False).items():
                    self.assertEqual(kw[k],v)
                self.assertIsNone(ds._hdf5_file)
            self.config.train.num_validation_data_workers = None
            make_data_loader(self.config,self.valid,validation=True)
            self.assertEqual(constructor.call_args.kwargs['num_workers'],1)

    def test_zero_worker_fallback_and_spawn_pickle_drop_handle(self):
        parent_file = self.train.hdf5_file
        restored = pickle.loads(pickle.dumps(self.train))
        self.addCleanup(restored.close_and_delete_hdf5_handle)
        self.assertIsNone(restored._hdf5_file)
        self.assertTrue(parent_file.id.valid)
        self.config.train.num_data_workers = 0
        loader = make_data_loader(self.config,self.train)
        self.assertFalse(loader.persistent_workers)
        self.assertIsNone(loader.prefetch_factor)
        self.assertIsNone(loader.multiprocessing_context)
        self.assertEqual(next(iter(loader))['actions'].shape,(8,16,10))

    def test_eight_spawn_workers_per_split_have_independent_persistent_handles(self):
        # Parent handles are deliberately open before construction/serialization.
        _ = self.train.hdf5_file; _ = self.valid.hdf5_file
        for validation,ds in [(False,self.train),(True,self.valid)]:
            expected = np.stack([ds[i]['actions'] for i in range(len(ds))])
            loader = make_data_loader(self.config,ds,validation=validation)
            self.assertEqual(loader.num_workers,8)
            self.assertTrue(loader.pin_memory and loader.persistent_workers)
            self.assertEqual(loader.prefetch_factor,2)
            self.assertEqual(loader.multiprocessing_context.get_start_method(),'spawn')
            pids = None
            try:
                for epoch in range(2):
                    seen=set();current=set()
                    for batch in loader:
                        ids=batch['source_index'].numpy()
                        np.testing.assert_allclose(batch['actions'].numpy(),expected[ids],rtol=0,atol=0)
                        np.testing.assert_array_equal(batch['reader_pid'],batch['handle_pid'])
                        self.assertTrue(batch['read_only'].all())
                        current.update(batch['reader_pid'].tolist());seen.update(ids.tolist())
                    self.assertEqual(len(current),8);self.assertNotIn(os.getpid(),current)
                    self.assertEqual(seen,set(range(64)))
                    if pids is not None:self.assertEqual(current,pids)
                    pids=current
                self.assertIsNone(ds._hdf5_file)
            finally:
                if loader._iterator is not None:loader._iterator._shutdown_workers()


if __name__ == '__main__':unittest.main()

"""Safety and scientific-audit checks for the final notebook controller."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from milho_experiment.final_pipeline import FinalPipeline, Settings, sha, write


class FinalPipelineTests(unittest.TestCase):
    def test_rejects_escaping_run_ids_and_duplicate_seasons(self):
        for name in ('../old_run','a/b','/tmp/x'):
            with self.assertRaises(ValueError): Settings(run_id=name)
        with self.assertRaises(ValueError): Settings(seasons=('2324','2324'))
        with self.assertRaises(ValueError): Settings(mode='consult',input_policy='raw')

    def test_default_is_consultation_and_cancelled_generator_is_not_selected(self):
        pipeline=FinalPipeline()
        self.assertEqual(pipeline.settings.mode,'consult')
        self.assertFalse(pipeline.settings.include_generators)
        self.assertFalse(pipeline.plan().trains_gan.any())

    def test_consultation_does_not_launch_training_or_commands(self):
        with tempfile.TemporaryDirectory() as d:
            pipeline=FinalPipeline(root=Path(d));pipeline.done.add('prepare')
            with patch.object(pipeline,'_train_group') as training, patch.object(pipeline,'_command') as command, \
                 patch.object(pipeline,'audit_main',return_value=pd.DataFrame()) as audit:
                pipeline.execute('main')
            training.assert_not_called();command.assert_not_called();audit.assert_called_once()

    def test_notebook_stage_order_is_enforced(self):
        with tempfile.TemporaryDirectory() as d:
            pipeline=FinalPipeline(root=Path(d))
            with self.assertRaises(RuntimeError):pipeline.execute('main')
            pipeline.done.add('prepare')
            with self.assertRaises(RuntimeError):pipeline.execute('figures')

    def test_cancelled_architecture_is_not_presented_as_complete(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/'artifacts/runs/2324_generator_ablation_e2000'
            write(run/'status.json',{'phase':'cancelled'})
            pipeline=FinalPipeline(root=root)
            frame=pipeline.inventory_architectures(root).set_index('experiment')
            self.assertEqual(frame.loc['generators','state'],'cancelled')
            self.assertFalse(frame.loc['generators','complete'])

    def test_absent_maps_are_not_filled_with_zero(self):
        with tempfile.TemporaryDirectory() as d:
            pipeline=FinalPipeline(root=Path(d))
            frame=pipeline.inventory_maps(Path(d))
            self.assertEqual(len(frame),6)
            self.assertTrue(frame.state.eq('missing').all())
            self.assertNotIn('r2',frame)

    def test_read_only_figure_copy_rejects_tampered_image(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'source/2324';source.mkdir(parents=True)
            file=source/'figure.png';file.write_bytes(b'original')
            write(source/'proveniencia.json',{'outputs':{'figure.png':sha(file)}})
            file.write_bytes(b'changed')
            pipeline=FinalPipeline(Settings(seasons=('2324',)),root)
            with self.assertRaises(AssertionError):pipeline._copy_figures(root/'source',root/'copy')
            self.assertFalse((root/'copy').exists())

    def test_failed_worker_is_logged_and_never_marked_complete(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'src/milho_experiment').mkdir(parents=True)
            (root/'src/milho_experiment/final_pipeline.py').write_text('pass\n')
            pipeline=FinalPipeline(root=root);pipeline.out.mkdir(parents=True)
            with patch('milho_experiment.final_pipeline.subprocess.run',side_effect=subprocess.CalledProcessError(2,['worker'])):
                with self.assertRaises(subprocess.CalledProcessError):pipeline._command('test','test')
            state=json.loads((pipeline.out/'stages/test.json').read_text())
            self.assertEqual(state['state'],'failed')
            self.assertIn('CalledProcessError',state['error'])

    def test_resume_checks_output_hash_before_skipping(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'src/milho_experiment').mkdir(parents=True)
            (root/'src/milho_experiment/final_pipeline.py').write_text('pass\n')
            pipeline=FinalPipeline(root=root);pipeline.out.mkdir(parents=True)
            result=pipeline.out/'result.csv';result.write_text('good\n')
            def run(*args,**kwargs):
                write(pipeline.out/'receipts/test.json',{'outputs':[str(result)]})
            with patch('milho_experiment.final_pipeline.subprocess.run',side_effect=run) as command:
                pipeline._command('test','test');pipeline._command('test','test')
                self.assertEqual(command.call_count,1)
                result.write_text('tampered\n')
                pipeline._command('test','test')
                self.assertEqual(command.call_count,2)


    def test_corrected_individual_variant_summary_is_included(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            run=root/'artifacts/runs/2324_parcel131_only/variants/hinge/biomassa'
            run.mkdir(parents=True)
            pd.DataFrame([dict(scenario='augment_hybrid',r2=.5,n=24)]).to_csv(run/'summary.csv',index=False)
            pipeline=FinalPipeline(Settings(seasons=('2324',)),root)
            frame=pipeline.inventory_variants(root)
            self.assertEqual(len(frame),1)
            self.assertEqual(frame.iloc[0]['stage'],'hinge')
            self.assertEqual(frame.iloc[0]['kind'],'individual_variant')

    def test_stale_completion_does_not_override_cancelled_status(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/'artifacts/runs/2324_generator_ablation_e2000'
            write(run/'status.json',{'phase':'cancelled'})
            write(run/'completion.json',{'complete':True})
            (run/'summary.csv').write_text('r2\n0.9\n')
            frame=FinalPipeline(root=root).inventory_architectures(root).set_index('experiment')
            self.assertFalse(frame.loc['generators','complete'])

    def test_retraining_workspace_copies_inputs_without_importing_old_weights(self):
        from milho_experiment.final_pipeline import PREPARED
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ('src','scripts','configs','data','pytorch-CycleGAN-and-pix2pix'):
                (root/name).mkdir()
            for name in ('pyproject.toml','uv.lock'):(root/name).write_text('fixture\n')
            (root/'src/code.py').write_text('value = 1\n')
            for relative in PREPARED:
                dest=root/relative;dest.mkdir(parents=True)
                (dest/'manifest.csv').write_text('fixture\n')
                (dest/'crop.npy').write_bytes(b'frozen-image')
            historical=root/'artifacts/runs/historical'
            historical.mkdir();(historical/'weights.pth').write_bytes(b'old-model')
            pipeline=FinalPipeline(Settings(mode='retrain',include_modern=False),root)
            pipeline._workspace()
            copied=pipeline.work/PREPARED[0]/'crop.npy'
            self.assertFalse(copied.is_symlink())
            self.assertTrue(copied.resolve().is_relative_to(pipeline.work))
            copied.write_bytes(b'changed-copy')
            self.assertEqual((root/PREPARED[0]/'crop.npy').read_bytes(),b'frozen-image')
            self.assertFalse(list(pipeline.work.rglob('*.pth')))
            (root/'src/code.py').write_text('value = 2\n')
            with self.assertRaises(ValueError):pipeline._workspace()


if __name__=='__main__':unittest.main()

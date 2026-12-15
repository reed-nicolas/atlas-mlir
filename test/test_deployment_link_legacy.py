import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from atlas_mlir import deployment_link as d
from atlas_mlir.deploy import Refusal
from test_deployment_link import StackObjects


class GeneratedStackTests(StackObjects, unittest.TestCase):
    def test_resident_regions_load_their_image_by_direct_call_so_the_bound_accepts_them(self):
        """The resident runtime's call shape: a region binds and loads its image, then dispatches with the status.

        The image load reaches the host transport through an indirect call. Passed as a callback, the region's
        load is address-taken, so that indirect call may reach it and the bound refuses a cycle; called directly,
        the bound accepts it.
        """
        from atlas_mlir_native.quantized_loop_c import _resident_dispatch_helpers
        helpers = _resident_dispatch_helpers()
        self.assertIn('void *const *outputs,atlas_host_result loaded) {', helpers)
        self.assertNotIn('(*load)', helpers)
        common = ('typedef int (*transport)(int);\n'
                  '__attribute__((noinline)) int host_write(int x) { volatile char b[16]; b[0] = (char)x; return b[0]; }\n'
                  '__attribute__((noinline)) int host_read(int x) { volatile char b[8]; b[0] = (char)x; return b[0]; }\n'
                  'static transport const host_io[] = {host_write, host_read};\n'
                  '__attribute__((noinline)) int host_load(int x) { volatile char b[16]; b[0] = (char)x; '
                  'return host_io[x & 1](b[0]); }\n'
                  '__attribute__((noinline)) int region_resident_image_bind(int x) { return host_load(x) + 1; }\n'
                  '__attribute__((noinline)) int region_resident_load(int x) { return region_resident_image_bind(x); }\n')
        direct = common + ('__attribute__((noipa)) int dispatch(int x, int loaded) { volatile char b[32]; '
                           'b[0] = (char)x; return b[0] + loaded; }\n'
                           'int region(int x) { return dispatch(x, region_resident_load(x)); }\n')
        callback = common + ('__attribute__((noipa)) int dispatch(int x, int (*load)(int)) { volatile char b[32]; '
                             'b[0] = (char)x; return b[0] + load(x); }\n'
                             'int region(int x) { return dispatch(x, region_resident_load); }\n')
        objects, readelf = self.objects(direct)
        usage = d.generated_stack(objects, readelf)
        self.assertEqual(usage['generated_worst_path'][:2], ['region', 'region_resident_load'])
        objects, readelf = self.objects(callback)
        with self.assertRaisesRegex(Refusal, 'call cycle through .*region_resident_load'):
            d.generated_stack(objects, readelf)


def _host_elf(root, host, stack_end):
    """A fixed-address RISC-V ELF whose linked host starts at host and ends its stack at stack_end."""
    import shutil
    tools = [shutil.which('riscv64-unknown-elf-' + name) for name in ('as', 'ld')]
    if not all(tools):
        raise AssertionError('RISC-V as and ld are required')
    (root / 'host.s').write_text('.text\n.globl _start\n_start: ret\n')
    (root / 'host.ld').write_text(f'SECTIONS {{ . = {host:#x}; __text_start = .; .text : {{ *(.text) }} '
                                  f'__data_start = {host + 0x44e0:#x}; __stack_start = {stack_end - 8192:#x}; '
                                  f'__stack_end = {stack_end:#x}; }}')
    subprocess.run([tools[0], str(root / 'host.s'), '-o', str(root / 'host.o')], check=True)
    subprocess.run([tools[1], '-T', str(root / 'host.ld'), str(root / 'host.o'), '-o', str(root / 'sizing.elf')],
                   check=True)
    return root / 'sizing.elf'


class HostArchiveTests(unittest.TestCase):
    def measured(self, host, stack_end):
        from atlas_mlir_native.soc import SOC
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        out = Path(temporary.name) / 'deploy'
        (out / 'compiled/application').mkdir(parents=True)
        (out / 'objects').mkdir()
        (out / 'compiled/application/deployment.json').write_text(json.dumps(dict(host_allocation=dict(address=host))))
        _host_elf(out / 'objects', host, stack_end)
        context = dict(out=out)
        def objects(context):
            context['objects'] = dict(root=out / 'objects', host_linked=dict(__stack_end=stack_end, bytes=stack_end - host))
            return context['objects']
        return SOC.memory_region('ddr'), out, context, objects

    def test_measured_host_binds_the_window_after_it_through_merlins_budget(self):
        # The measuring link puts the host after the window data; Merlin measures its code, runtime, and stack from
        # the ELF's symbols, and the window starts at the first page after that host moved to the DDR base.
        from merlin.compiler.build.memory_budget import budget_window
        ddr, out, context, objects = self.measured(0x80005000, 0x80005000 + 0x6a20)
        arguments = ['-o', out / 'compiled']
        with patch.object(d, 'objects', side_effect=objects):
            bound = d.measure_host(context, arguments)
        self.assertEqual(bound, ['-o', str(out / 'compiled'), '--memory-budget', str(out / 'measure/budget.json')])
        self.assertEqual(sorted(p.name for p in (out / 'measure').iterdir()), ['budget.json', 'compiled', 'host.json', 'objects'])
        self.assertFalse((out / 'compiled').exists() or 'objects' in context)
        record = json.loads((out / 'measure/budget.json').read_text())
        self.assertEqual(budget_window(record), (ddr.base + 0x7000, ddr.capacity_bytes - 0x7000))
        self.assertEqual({(row['kind'], row['base'], row['size_bytes']) for row in record['reservations'] if row['size_bytes']},
                         {('code', ddr.base, 0x44e0), ('runtime', ddr.base + 0x44e0, 0x6a20 - 8192 - 0x44e0),
                          ('stack', ddr.base + 0x6a20 - 8192, 8192)})
        self.assertTrue(all('ELF sha256:' in row['evidence'] for row in record['reservations'] if row['size_bytes']))
        host = json.loads((out / 'measure/host.json').read_text())
        self.assertEqual((host['reserved_bytes'], host['window_base']), (0x7000, ddr.base + 0x7000))
        # The final link is measured again: the window must lie in the free range its linked host leaves.
        final = _host_elf(out / 'measure', ddr.base, ddr.base + 0x6a20)
        window = dict(address=ddr.base + 0x7000, bytes=0x1000)
        self.assertEqual(d.final_budget_check(final, dict(window=window))['free_ranges'], [[ddr.base + 0x7000, ddr.end]])
        with self.assertRaisesRegex(Refusal, 'overlaps the device window'):
            d.final_budget_check(final, dict(window=dict(window, address=ddr.base + 0x6000)))

    def test_measured_host_over_the_declared_ddr_refuses_before_moving_outputs(self):
        ddr, out, context, objects = self.measured(0x80005000, 0x80005000 + (1 << 30))
        with patch.object(d, 'objects', side_effect=objects):
            with self.assertRaisesRegex(Refusal, 'measured host does not fit the declared DDR'):
                d.measure_host(context, [])
        self.assertTrue((out / 'compiled').is_dir())
        self.assertFalse((out / 'measure').exists())

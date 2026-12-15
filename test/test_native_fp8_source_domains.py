"""Execute emitted FP8 guards over every byte, including finite exponent 15."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest

from atlas_mlir_native.contraction_source_c import fp8_invalid_c


class SourceDomainTests(unittest.TestCase):
    def test_selected_finite_top_and_legacy_refusal(self):
        source = '#include <stdint.h>\n'
        for name, finite_top in (("legacy",False),("selected",True)):
            source += f'int {name}(unsigned code) {{ return !{fp8_invalid_c("code",finite_top=finite_top)}; }}\n'
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);(root/'guard.c').write_text(source)
            subprocess.run(['gcc','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC',str(root/'guard.c'),'-o',str(root/'guard.so')],check=True)
            lib=ctypes.CDLL(str(root/'guard.so'))
            for code in range(256):
                magnitude=code&127
                self.assertEqual(bool(lib.selected(code)),code==0 or 8<=magnitude<=126)
                self.assertEqual(bool(lib.legacy(code)),code==0 or 8<=magnitude<=119)
            for code in (0x7e,0xfe):
                self.assertEqual(lib.selected(code),1)
                self.assertEqual(lib.legacy(code),0)
            for code in (0x7f,0xff,0x80,0x01,0x81):
                self.assertEqual(lib.selected(code),0)


if __name__=='__main__':
    unittest.main()

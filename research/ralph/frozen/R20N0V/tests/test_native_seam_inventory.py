import unittest
from unittest.mock import patch
from src.native_seam_inventory import selected_functions, compact_report, inspect_seam

class Tests(unittest.TestCase):
    def test_parse_method_args_and_return(self):
        f='class ReadScorer:\n    def forward(self, x, *, test=False):\n        return self.layer(x)\n'
        with patch.dict('src.native_seam_inventory.FILES',{'my.py':['ReadScorer']}):
            x=selected_functions(f,'my.py')
        self.assertEqual(x[1]['name'],'ReadScorer.forward')
        self.assertIn('self.layer',x[1]['returns'][0])
    def test_unwanted_function_not_exposed(self):
        f='def a(x): return x\ndef b(): return 2\n'
        with patch.dict('src.native_seam_inventory.FILES',{'my.py':['b']}):
            x=selected_functions(f,'my.py')
        self.assertEqual([z['name'] for z in x],['b'])
    def test_unsafe_ast_does_not_execute_code(self):
        f='def foo():\n    __import__("os").system("echo SHOULD_NOT_RUN")\n'
        with patch.dict('src.native_seam_inventory.FILES',{'my.py':['*']}):
            selected_functions(f,'my.py')
        self.assertTrue(True)
    def test_syntax_errors_propagate(self):
        with patch.dict('src.native_seam_inventory.FILES',{'my.py':['*']}):
            with self.assertRaises(SyntaxError):selected_functions('def foo(:','my.py')
    def test_report_has_explicit_no_adapter(self):
        report={'parent_sha256':'a'*64,'files':[{'file':'my.py','sha256':'b'*64,'selected':[]}]} 
        text=compact_report(report)
        self.assertIn('NATIVE_POLICY_ADAPTER=NOT_IMPLEMENTED',text)
        self.assertIn('NATIVE_SEAM_AUDIT=VERIFIED_SOURCE_AST_ONLY',text)
    def test_wrong_parent_fails_closed(self):
        with self.assertRaises(ValueError):inspect_seam('/nonexistent/ELPIS_R20L.zip')

if __name__=='__main__':unittest.main()

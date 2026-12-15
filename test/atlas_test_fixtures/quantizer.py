from atlas_mlir_native.native_support import TARGET_IDENTITY
from merlin.compiler.semantic.model import KernelRequest, SemanticNode, TensorType


def quantizer_source(dtype='bf16',fixed=-7,count=65536):
    x=SemanticNode('x','input',(),TensorType((count,),dtype,'raw-bit-pattern'),effect='input')
    attrs=tuple(sorted(dict(semantic_kind='static_activation_quantizer',mode='static',code_dtype='uint8',
        weight_format='atlas_e4m3',exponent_dtype='int32',dequantization='e4m3(code)*2^exponent',
        reduce='tensor',rule='ref',static_exp=fixed,tag='',rows=32).items()))
    codes=SemanticNode('codes','atlas.quantize_act.codes',('x',),TensorType((count,),'i8','raw-bit-pattern'),attrs)
    exponent=SemanticNode('exponent','atlas.quantize_act.exponent',('x',),TensorType((),'i32','raw-bit-pattern'),attrs)
    return KernelRequest((x,codes,exponent),('codes','exponent'),('external','external'),(('x','external'),),TARGET_IDENTITY,'diagnostic')

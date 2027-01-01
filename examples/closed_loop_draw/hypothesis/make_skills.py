"""A copy of her skills with: divide gives only the number; remainder is its own skill; division takes away with its own copy of subtract,
so the five-sums block (which watches 'add' and 'subtract') stops what she is ASKED, not a step inside a division."""
import sys, json, copy
here=str(__import__('pathlib').Path(__file__).resolve().parent)+'/..'
sys.path[:0]=[here, here+'/..', here+'/../..']
from skill_codec import assemble, assemble_shapes
from src.closed_loop import skills as S
load=lambda n: json.load(open(f'{here}/skills/count/{n}.skill.json'))
m=S.SkillMemory(); m.load(__import__('os').environ['HYP_DATA']+f'/skills_copy.npz')
def rename(spec):
    s=copy.deepcopy(spec)
    for ln in s["lines"]:
        if ln[0]=="do" and ln[1]=="subtract": ln[1]="step-down"
    return s
step=rename(load("subtract")); div=rename(load("divide"))
assert div["lines"][20]==["if_equal","rest","0",24]
rem=copy.deepcopy(div); div["lines"][20]=["stop","q"]; rem["lines"][20]=["stop","rest"]; rem["shapes"]=["remainder of [x] / [y]"]
assert m.learn("step-down", assemble(step)) and m.learn("divide", assemble(div)) and m.learn("remainder", assemble(rem)), m.refused
for row in assemble_shapes(rem,"remainder"): assert m.learn_shape(row), m.refused
m.save(__import__('os').environ['HYP_DATA']+'/skills_fixed.npz')

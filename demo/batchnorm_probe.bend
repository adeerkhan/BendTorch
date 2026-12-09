# BatchNorm2d probe: one train forward and one eval forward on the same parameters, printing
# y and the running buffers as raw words. reference/batchnorm_check.py compares all of them
# against torch.nn.BatchNorm2d.
#
#   train  8 rows of 4 channels: y uses the batch's statistics, the buffers move
#   eval   the same parameters: y uses the buffers, which do not move
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import ../torch/main.bend as T

def R() -> Nat: 8n
def C() -> Nat: 4n

def vals(+k: Nat, +i: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{(((F32.from_nat(Nat.mod(Nat.mul(i, 7n), 11n)) - 5.0 : F32) / 3.0 : F32)), vals(q, Nat.add(i, 1n))}

# weight and bias from cells 1 and 3, running mean from 5, running var from a positive list
def params() -> T.Two<T.LN<C>, T.LN<C>>:
  T.Two{T.LN{TA.Mat.from_list(1n, C(), vals(C(), 1n)), TA.Mat.from_list(1n, C(), vals(C(), 3n))},
    T.LN{TA.Mat.from_list(1n, C(), vals(C(), 5n)), TA.Mat.from_list(1n, C(), [0.5, 1.5, 2.0, 0.25])}}

def xm() -> TA.Mat<R(), C()>:
  TA.Mat.from_list(R(), C(), vals(Nat.mul(R(), C()), 0n))

def show2(p: T.Two<T.LN<C>, T.LN<C>>, y: TA.Mat<R(), C()>) -> IO(Unit):
  match p:
    case T.Two{T.LN{g, b}, T.LN{m, v}}:
      do IO<Unit>:
        T.Mat.print(R(), C(), "y", y)
        T.Mat.print(1n, C(), "mean", m)
        T.Mat.print(1n, C(), "var", v)

def show(r: T.Fwd<T.Two<T.LN<C>, T.LN<C>>, TA.Mat<R(), C()>, T.BNS<R(), C()>>) -> IO(Unit):
  match r:
    case T.Fwd{p, y, s}:
      show2(p, y)

def main() -> IO(Unit):
  do IO<Unit>:
    x : TA.Mat<R(), C()> <- IO.pure(TA.Mat<R(), C()>, xm())
    ft : T.Fwd<T.Two<T.LN<C>, T.LN<C>>, TA.Mat<R(), C()>, T.BNS<R(), C()>> <- IO.pure(T.Fwd<T.Two<T.LN<C>, T.LN<C>>, TA.Mat<R(), C()>, T.BNS<R(), C()>>,
      T.bn_fwd(R(), C(), True{}, 0.1, 0.00001, params(), x))
    show(ft)
    x2 : TA.Mat<R(), C()> <- IO.pure(TA.Mat<R(), C()>, xm())
    fe : T.Fwd<T.Two<T.LN<C>, T.LN<C>>, TA.Mat<R(), C()>, T.BNS<R(), C()>> <- IO.pure(T.Fwd<T.Two<T.LN<C>, T.LN<C>>, TA.Mat<R(), C()>, T.BNS<R(), C()>>,
      T.bn_fwd(R(), C(), False{}, 0.1, 0.00001, params(), x2))
    show(fe)

#import "style.typ": *
#import "first-seven.typ": *
#show: paper.with(
  title: [One Key per Pair \ Stability of the attention quotient under causal pair selection],
  short: [One Key per Pair - Stability of Causal Attention],
  author: "Stephane LEOPOLD",
  info: [Attention memory / Mathematical analysis #h(7pt) Vol. I #h(7pt) 18 December 2026],
  abstract: [We study two approximations to causal attention in a frozen language model. The first replaces the exponential by an affine function and stores three moments of the prefix. The second keeps the exponential and assigns twice the original weight to one member of each completed pair. We derive a centered error identity and a bound that separates the dispersion of paired values from the imbalance of their scores. A two-key counterexample shows why preserving the denominator alone cannot guarantee an accurate output. We then give the finite recurrence evaluated in the companion experiments.],
)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set text(size: 9.5pt)

#study-detail[*Keywords* #h(6pt) causal attention, exponential kernel, key-value memory, deterministic selection.]

= The attention quotient
For one head and a prefix of length $t>=1$, let $q,k_i in RR^d$ be a query and its keys. Write $v_i in RR^p$ for the values and $alpha>0$ for the model's scale. With $s_i=alpha q^top k_i$ and $a_i=exp(s_i)$, scaled dot-product attention returns

$ Z=sum_(i=1)^t a_i, quad N=sum_(i=1)^t a_i v_i, quad y=N/Z. $

The partition sum $Z$ is positive, so $y$ lies in the convex hull of the values. A conventional cache stores $(k_i,v_i)$ for future queries. Its payload grows linearly with $t$ at fixed dimension and precision.

== Representation and execution
Changing the weights can preserve the answer while leaving all storage allocated. A constant-size state can also compute an inaccurate approximation exactly. We therefore separate approximation error, state size and the time needed to read the state.

#study-note[Scope.][R040, R058 and R059 identify experimental variants in this study. The propositions concern finite-dimensional vectors in real arithmetic. Volume II reports the floating-point measurements.]

= An affine summary of the prefix
Let $mu=t^(-1) sum_i s_i$. In R040 we replace $a_i$ by $s_i+b$ with a common shift across all visible positions,

$ b=max(97/64, (47-14mu)/38). $

*Proposition 1. Sufficient moments.* Write $K=sum_i k_i$, $V=sum_i v_i$ and $C=sum_i k_i v_i^top$. Whenever $alpha q^top K+t b != 0$, the affine response is

$ y_"aff"=(alpha C^top q+b V)/(alpha q^top K + t b). $

*Proof.* The scores sum to $alpha q^top K$. The linear part of the numerator is $alpha sum_i v_i k_i^top q=alpha C^top q$. The constant part contributes $b V$. Dividing yields the stated formula. Appending a pair $(k,v)$ adds $k v^top$ to $C$ and the two vectors to their respective sums. #h(1fr) $square$

== Storage threshold
The three moments contain $d+p+d p$ scalars per key-value head. For $p=d=128$, the payload is 66,560 bytes in FP32. With $g$ heads and a shared four-byte counter, the comparison against a BF16 cache is

$ B_"aff"=66560 g+4, quad B_"KV"=512 g t. $

The first favorable integer length is 131. This comparison excludes workspaces, model weights and allocator reservations. The Qwen4 pilot uses a different head dimension.

== Positivity and loss of contrast
A guarded variant also tracks $M=max_i norm(k_i)$ and uses $b'=max(b,alpha norm(q)M+1/256)$. By Cauchy-Schwarz, $s_i+b'>=1/256$, hence the denominator is at least $t/256$.

For fixed scores $s_i>s_j$, the ratio $(s_i+b')/(s_j+b')$ tends to one as the shift grows. The exponential ratio stays at $exp(s_i-s_j)$. The guard can stabilize division while erasing the preference for an informative key.

#study-note[Empirical check.][The guarded formula has positive weights in real arithmetic. Applied to the first five layers of four models, it recovered zero of the sixteen requested codes.]

= Selecting a representative per pair
Consider disjoint pairs $(i_j,l_j)$ and signs $sigma_j in {-1,+1}$. Multiply each pair's weights by $(1+sigma_j,1-sigma_j)$. All other multipliers equal one. Let $tilde(Z)$ and $tilde(N)$ denote the resulting sums and $tilde(y)=tilde(N)/tilde(Z)$. Each pair keeps a strictly positive term, so $tilde(Z)>0$.

*Proposition 2. Centered error identity.* Write $Delta Z=tilde(Z)-Z$. Then

$ tilde(y)-y = (sum_j sigma_j (a_(i_j)(v_(i_j)-y)-a_(l_j)(v_(l_j)-y)))/(Z+Delta Z). $

*Proof.* Subtract $y tilde(Z)$ from the modified numerator. The original terms cancel because $N-y Z=0$. The signed differences are precisely the remaining terms. #h(1fr) $square$

== A bound that accounts for the values
For pair $(i,l)$, define $A_j=(a_i+a_l)/2$, $B_j=a_i-a_l$ and $u_j=(v_i+v_l)/2$. The unsigned term in (5) equals $A_j(v_i-v_l)+B_j(u_j-y)$. If $abs(Delta Z)<=epsilon Z$ for $0<=epsilon<1$, the triangle inequality gives

$ norm(tilde(y)-y) <= (sum_j (A_j norm(v_i-v_l)+abs(B_j) norm(u_j-y)))/((1-epsilon) Z). $

Here $i,l$ are the indices of pair $j$ in each summand. Similar values reduce the first contribution. Similar scores reduce the second. Both contributions can matter even for adjacent positions.

#study-note[Counterexample.][Take two identical keys and scalar values $1$ and $-1$. Their weights are equal. Both choices preserve the denominator exactly. The original response is zero and either selection gives $1$ or $-1$, an absolute error of one.]

== A random choice can bias the quotient
With independent fair signs the modified sums are separately unbiased. With weights 2 and 1 and values 1 and 0, the exact output is $2/3$ while $op("E")[tilde(y)]=1/2$. The rules studied below make deterministic choices.

= From a kernel to a sign sequence
Within each block of 32 positions, we center the keys. Keys and probes are scaled by $sqrt(alpha)$ and clipped to norm $sqrt(ln(256)/4)$ for sign selection only. The final read uses the model's original scores. The kernel $K(x,y)=exp(x^top y)$ is positive semidefinite by its power series, since each power of a dot product is a tensor inner product.

Let $phi$ be a feature map of this kernel. For $m=16$, define $f_j=phi(k_(2j-1))-phi(k_(2j))$ on the transformed keys and $G_(i j)=⟨ f_i,f_j ⟩$. The tests $u_r$ consist of $c$ embedded query probes and $m$ guard directions $f_j/4$. Each query head contributes eight probes at positions 4, 8, ..., 32 within the block.

== Backward recursion
Initialize $z_(i r)=⟨ f_i,u_r ⟩$. At step $j=m,...,1$, take $d_(j r)=z_(j r)$ except for guards of index $l<=j$, for which $d_(j r)=0$. Then replace each $z_(i r)$ by $z_(i r)-G_(i j)d_(j r)/tau$. With $tau=32$, set

$ e_(j r)=1/2 (2-G_(j j)/tau)d_(j r)^2, quad E_(j r)=sum_(i<=j)e_(i r). $

== Forward selection
Start with $x=0$. At step $j$, let $b_j=sum_(i<j)sigma_i G_(j i)$ and $h_r=x_r+b_j d_(j r)/tau$. Choose the sign minimizing

$ sum_r lambda_r exp(L_(j r)) cosh(h_r+sigma d_(j r)), quad sigma in {-1,+1}. $

The base weights are $1/c$ for probes and $exp(-tau/384)/m$ for guards. Break ties in favor of $+1$. Update $x_r=h_r+sigma_j d_(j r)$.

#study-table(3, 1, [The normalization changes the relative weight of individual tests. Scaling the whole objective by a positive constant would leave the decision unchanged.],
[Variant],[Exponent $L_(j r)$],[Effect on each test],
[R058],[$E_(m r)-E_(j r)$],[Residual energy],
[R059],[$-E_(j r)$],[Divide by $exp(E_(m r))$])

= Causality and limits
The first four tokens remain untouched. A full block is eligible only if another input token follows it. Its multipliers apply only to queries strictly after that block. The last incomplete block and newly decoded tokens keep their original weights.

*Proposition 3. Causality.* At position $t$, the modified response is determined by the inputs through position $t$.

*Proof.* Every modified pair belongs to a block ending before $t$. Its probes and keys are functions of this block and its preceding context. All contractions and sign choices therefore depend only on earlier inputs. All other terms retain the original causal mask. Composition proves the claim across layers, and induction extends it to autoregressive decoding. #h(1fr) $square$

== Positions eligible for removal
For an input of length $n>=5$, each modified KV head assigns zero weight to $16 floor((n-5)/32)$ positions at the final input query. A block ending exactly at the input boundary stays intact during decoding. For a collection of inputs, we divide the total eligible count by the sum of unpadded input lengths. This fraction approaches one half for long inputs. The fraction across a model depends on the number and size of the layers modified.

#pagebreak(weak:true)
== Remaining error
The probes cover a finite set. A future query may favor a discarded key, and the sign rule ignores the values. Equation (6) suggests a way to test this failure mode by measuring within-pair differences in value space alongside the score imbalance.

The reference checks include 3,920 comparisons in a reduced construction and 440 window cases. They leave open the problem of obtaining uniform denominator control for arbitrary keys with zero failure probability, polynomial time and the target memory bound. No claim is made about asymptotic optimality.

#colbreak()
== References
#text(size:9pt)[
Vaswani, A. et al. (2017). #emph[Attention Is All You Need], § 3.2.1, Eq. 1. #link("https://arxiv.org/abs/1706.03762")[arXiv 1706.03762]. \
Zhang, Z. et al. (2023). #emph[H₂O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models]. #link("https://arxiv.org/abs/2306.14048")[arXiv 2306.14048]. \
LEOPOLD, S. (2026). #emph[One Key per Pair], Vol. II, Experimental Results, version 1.0. The sign recurrence is implemented in #raw("methods/pairing.py").]
#study-credit()

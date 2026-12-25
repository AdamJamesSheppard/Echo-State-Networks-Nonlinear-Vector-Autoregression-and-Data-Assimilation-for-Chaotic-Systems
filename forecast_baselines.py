"""Fixed-split Lorenz-63 forecast illustration: persistence, linear, NVAR, ESN.

The learned models predict the next observed state; all inputs precede targets.
Autonomous rollout is a separate problem and no multi-step accuracy is claimed.
"""
import numpy as np
from scipy.integrate import solve_ivp


def lorenz(t, u):
    x, y, z = u
    return [10*(y-x), x*(28-z)-y, x*y-8*z/3]


def trajectory():
    t = np.linspace(0, 40, 4001)
    result = solve_ivp(lorenz, (t[0], t[-1]), [1., 1., 1.], t_eval=t,
                       method="DOP853", rtol=1e-10, atol=1e-12)
    if not result.success:
        raise RuntimeError(result.message)
    return t, result.y.T


def lagged(states, delay=2):
    if delay < 1 or len(states) <= delay:
        raise ValueError("Insufficient history")
    # Row k (input time i) predicts observed state at time i+1.
    features = np.concatenate([states[delay-1-j:len(states)-1-j]
                               for j in range(delay)], axis=1)
    return features, states[delay:], np.arange(delay, len(states))


def polynomial(x):
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((x, x[:, i]*x[:, j]))


def reservoir_features(x, seed=42, size=48):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(size, size))
    w *= .85 / max(abs(np.linalg.eigvals(w)))
    win = rng.normal(scale=.15, size=(size, x.shape[1]))
    r = np.zeros(size)
    history = []
    for u in x:
        r = .5*r + .5*np.tanh(w@r + win@u)
        history.append(r.copy())
    return np.column_stack((x, np.array(history)))


def ridge_predict(x, target, train, test, alpha=1e-3):
    # Standardisation, centring, and coefficient estimation use training rows only.
    xm = x[train].mean(axis=0)
    xs = x[train].std(axis=0)
    xs[xs == 0] = 1
    z = (x[train]-xm)/xs
    ym = target[train].mean(axis=0)
    coef = np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]), z.T@(target[train]-ym))
    return (x[test]-xm)/xs@coef+ym


def evaluate(states, split=2800, washout=100):
    lag, target, index = lagged(states)
    train = (index < split) & (index >= washout)
    test = index >= split
    if train.sum() < 3 or test.sum() < 1:
        raise ValueError("Invalid split or washout")
    # All model features use observed history, including ESN state at each input time.
    # Scaling the reservoir input uses only training rows.
    scale = lag[train].std(axis=0)
    scale[scale == 0] = 1
    x = (lag-lag[train].mean(axis=0))/scale
    predictions = {"Persistence":lag[test,:3]}
    for name, feats in [("Linear",x),("Quadratic NVAR",polynomial(x)),
                        ("ESN",reservoir_features(x))]:
        predictions[name] = ridge_predict(feats,target,train,test)
    return index[test],target[test],predictions


def main():
    import matplotlib.pyplot as plt
    t, states = trajectory()
    indices, actual, preds = evaluate(states)
    report={k:float(np.sqrt(np.mean((v-actual)**2))) for k,v in preds.items()}
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    n=200
    axes[0].plot(t[indices[:n]],actual[:n,0],label="Observed",lw=2)
    for name,p in preds.items(): axes[0].plot(t[indices[:n]],p[:n,0],label=name,alpha=.8)
    axes[0].set(title="Aligned one-step forecasts",xlabel="Time",ylabel="x component")
    axes[0].legend(fontsize=7)
    names=list(report); values=list(report.values())
    axes[1].scatter(values,names,s=55,color="#276c97")
    axes[1].set_xscale("log")
    axes[1].set_xlim(min(values)/2,max(values)*3)
    axes[1].grid(axis="x",which="both",alpha=.2)
    for i,value in enumerate(values):
        axes[1].annotate(f"{value:.3g}",(value,i),xytext=(5,0),textcoords="offset points",va="center",fontsize=8)
    axes[1].set(xlabel="RMSE (log scale)",title="Same held-out samples")
    fig.savefig("forecast_baselines.svg");plt.close(fig)
    print(report)


if __name__=="__main__":main()

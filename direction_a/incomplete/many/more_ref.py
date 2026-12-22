"""Match six ensemble members using the same supervised source tasks."""
import train_many as tr

EXTRA=(173,179,181)

if __name__=='__main__':
    tr.MODELS={'ref':tr.Residual}
    for seed in EXTRA:
        tr.fit('wide',seed)

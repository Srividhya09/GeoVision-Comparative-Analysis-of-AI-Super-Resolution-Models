import pandas as pd
import matplotlib.pyplot as plt

def plot_metrics(df):
    fig, ax = plt.subplots()
    df.plot(kind="bar", ax=ax)
    plt.ylabel("Score")
    plt.xticks(rotation=0)
    return fig

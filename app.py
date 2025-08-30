import streamlit as st
import json
import matplotlib.pyplot as plt
import os
import pandas as pd

def plot_metrics(metrics_dict, title, compare=False, keys=None):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    colors = ['blue', 'orange', 'green', 'red']
    for idx, key in enumerate(keys if compare else [title]):
        metrics = metrics_dict[key]
        epochs = range(1, len(metrics['train_losses']) + 1)
        axs[0].plot(epochs, metrics['train_losses'], label=f'{key} Train Loss', color=colors[idx % len(colors)], linestyle='-')
        axs[0].plot(epochs, metrics['val_losses'], label=f'{key} Val Loss', color=colors[idx % len(colors)], linestyle='--')
        axs[1].plot(epochs, metrics['train_accuracies'], label=f'{key} Train Acc', color=colors[idx % len(colors)], linestyle='-')
        axs[1].plot(epochs, metrics['val_accuracies'], label=f'{key} Val Acc', color=colors[idx % len(colors)], linestyle='--')
    axs[0].set_title('Loss Comparison' if compare else f'{title} - Loss')
    axs[0].set_xlabel('Epochs')
    axs[0].set_ylabel('Loss')
    axs[0].legend()
    axs[0].grid(True)
    axs[1].set_title('Accuracy Comparison' if compare else f'{title} - Accuracy')
    axs[1].set_xlabel('Epochs')
    axs[1].set_ylabel('Accuracy (%)')
    axs[1].legend()
    axs[1].grid(True)
    return fig

st.title("AlexNet Training Metrics Viewer")

metrics_files = {
    "CIFAR-10 Scratch": ("metrics_cifar10_scratch.json", "test_metrics_cifar10_scratch.json"),
    "CIFAR-10 Augmented": ("metrics_cifar10_aug.json", "test_metrics_cifar10_aug.json"),
    "CIFAR-100 Scratch": ("metrics_cifar100_scratch.json", "test_metrics_cifar100_scratch.json"),
    "CIFAR-100 Augmented": ("metrics_cifar100_aug.json", "test_metrics_cifar100_aug.json")
}

# Load all metrics for comparison
metrics_dict = {}
test_metrics_dict = {}
for key, (train_file, test_file) in metrics_files.items():
    if os.path.exists(train_file):
        with open(train_file, 'r') as f:
            metrics_dict[key] = json.load(f)
    if os.path.exists(test_file):
        with open(test_file, 'r') as f:
            test_metrics_dict[key] = json.load(f)

# Single plot selection
st.header("Single Dataset Visualization")
selected = st.selectbox("Select Metrics to View", list(metrics_files.keys()), key="single_select")
if selected and selected in metrics_dict:
    fig = plot_metrics(metrics_dict, selected)
    st.pyplot(fig)
    if selected in test_metrics_dict:
        st.write(f"**Test Metrics for {selected}**")
        st.write(f"Test Loss: {test_metrics_dict[selected]['test_loss']:.3f}")
        st.write(f"Test Accuracy: {test_metrics_dict[selected]['test_accuracy']:.2f}%")
else:
    st.error(f"Metrics for {selected} not found. Run main.py first.")

# Comparison plot
st.header("Compare Datasets")
selected_compare = st.multiselect("Select Datasets to Compare", list(metrics_files.keys()), key="compare_select")
if selected_compare and all(s in metrics_dict for s in selected_compare):
    fig = plot_metrics(metrics_dict, "Comparison", compare=True, keys=selected_compare)
    st.pyplot(fig)
else:
    st.warning("Select at least one valid dataset for comparison.")

# Metrics table
st.header("Final Metrics Table")
if metrics_dict:
    table_data = []
    for key in metrics_dict:
        metrics = metrics_dict[key]
        test_metrics = test_metrics_dict.get(key, {})
        table_data.append({
            "Dataset": key,
            "Final Train Loss": metrics['train_losses'][-1] if metrics['train_losses'] else "-",
            "Final Train Acc (%)": metrics['train_accuracies'][-1] if metrics['train_accuracies'] else "-",
            "Final Val Loss": metrics['val_losses'][-1] if metrics['val_losses'] else "-",
            "Final Val Acc (%)": metrics['val_accuracies'][-1] if metrics['val_accuracies'] else "-",
            "Test Loss": test_metrics.get('test_loss', "-"),
            "Test Acc (%)": test_metrics.get('test_accuracy', "-")
        })
    st.dataframe(pd.DataFrame(table_data))
else:
    st.error("No metrics available. Run main.py first.")
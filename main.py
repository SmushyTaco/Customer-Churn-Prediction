from __future__ import annotations

from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Sequence, Tuple, Union, cast

import customtkinter as ctk  # type: ignore
import joblib
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from pandas import DataFrame, Series
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


# ---------------------------------------------------------------------------
# CONSTANTS & GLOBAL CONFIGURATION
# ---------------------------------------------------------------------------

matplotlib.use("TkAgg")

ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")

PIPE_PATH: Path = Path("customer_churn_pipeline.pkl")
TEST_PATH: Path = Path("customer_churn_test.pkl")
RAW_DROP_COLS: List[str] = [
    "CustomerID",
    "Count",
    "Country",
    "State",
    "City",
    "Zip Code",
    "Lat Long",
    "Latitude",
    "Longitude",
    "Churn Label",
    "Churn Score",
    "CLTV",
    "Churn Reason",
]
BINARY_COLS: List[str] = [
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Phone Service",
    "Paperless Billing",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
]
CAT_COLS: List[str] = [
    "Gender",
    "Multiple Lines",
    "Internet Service",
    "Contract",
    "Payment Method",
]
NUM_COLS: List[str] = ["Tenure Months", "Monthly Charges", "Total Charges"]

_BINARY_MAP: Mapping[str, int] = {"Yes": 1, "No": 0}

# ---------------------------------------------------------------------------
# PRE‑PROCESSING HELPERS
# ---------------------------------------------------------------------------

def preprocess_raw(df: DataFrame) -> DataFrame:
    df = df.drop(columns=RAW_DROP_COLS, errors="ignore")
    for col in BINARY_COLS:
        df[col] = df[col].map(_BINARY_MAP).fillna(0).astype(int)
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce").fillna(0)
    df["Churn Value"] = df["Churn Value"].astype(int)
    return df

_PREPROCESSOR: ColumnTransformer = ColumnTransformer(
    transformers=[
        ("binary", "passthrough", BINARY_COLS),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("numeric", MinMaxScaler(), NUM_COLS),
    ],
    remainder="drop",
)

# ---------------------------------------------------------------------------
# TRAINING ROUTINE (returns pipeline + hold‑out data)
# ---------------------------------------------------------------------------

def train_model(xlsx_path: Union[str, Path]) -> Tuple[Pipeline, DataFrame, Series[int]]:
    df: DataFrame = pd.read_excel(xlsx_path)
    df = preprocess_raw(df)

    x: DataFrame = df.drop(columns=["Churn Value"])
    y: Series[int] = df["Churn Value"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    pipeline: Pipeline = Pipeline(
        steps=[
            ("prep", _PREPROCESSOR),
            (
                "clf",
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            ),
        ],
        memory=None,
    )

    pipeline.fit(x_train, y_train)
    joblib.dump(pipeline, PIPE_PATH)
    joblib.dump({"x_test": x_test, "y_test": y_test}, TEST_PATH)

    messagebox.showinfo(
        "Training Complete",
        "All training has been done and persisted!",
    )
    return pipeline, x_test, y_test

# ---------------------------------------------------------------------------
# GUI APPLICATION
# ---------------------------------------------------------------------------

class ChurnApp(ctk.CTk):  # type: ignore

    pipeline: Pipeline | None
    inputs: MutableMapping[str, Union[ctk.CTkEntry, ctk.CTkOptionMenu]]
    x_test: DataFrame | None
    y_test: Series[int] | None

    def __init__(self) -> None:
        super().__init__()
        self.title("Customer Churn Predictor")
        self.geometry("860x760")

        self.pipeline = joblib.load(PIPE_PATH) if PIPE_PATH.exists() else None
        if TEST_PATH.exists():
            test_dict: Dict[str, Any] = joblib.load(TEST_PATH)
            self.x_test = cast(DataFrame, test_dict.get("x_test"))
            self.y_test = cast(Series, test_dict.get("y_test"))  # type: ignore
        else:
            self.x_test = None
            self.y_test = None
        self.inputs = {}

        self._build_static_ui()
        if self.pipeline is not None:
            self._render_form()
            self._enable_eval_buttons()

    # ------------------------- UI BUILDERS -------------------------

    def _build_static_ui(self) -> None:
        # theme switch
        self.theme_switch: ctk.CTkSwitch = ctk.CTkSwitch(
            self, text="Dark Mode", command=self._toggle_theme
        )
        self.theme_switch.pack(pady=10)
        if ctk.get_appearance_mode().lower() == "dark":
            self.theme_switch.select()

        self.load_btn: ctk.CTkButton = ctk.CTkButton(
            self, text="Choose XLSX File", command=self._choose_file
        )
        self.load_btn.pack(pady=10)

        self.scroll: ctk.CTkScrollableFrame = ctk.CTkScrollableFrame(self, height=380)
        self.scroll.pack(fill="both", expand=True, padx=20, pady=20)

        form_btn_frame: ctk.CTkFrame = ctk.CTkFrame(self)
        form_btn_frame.pack(pady=10)
        self.predict_btn: ctk.CTkButton = ctk.CTkButton(
            form_btn_frame, text="Predict Churn", state="disabled", command=self._predict
        )
        self.predict_btn.pack(side="left", padx=10)
        self.reset_btn: ctk.CTkButton = ctk.CTkButton(
            form_btn_frame, text="Reset Form", state="disabled", command=self._reset_form
        )
        self.reset_btn.pack(side="left", padx=10)

        eval_frame: ctk.CTkFrame = ctk.CTkFrame(self)
        eval_frame.pack(pady=10)
        self.roc_btn: ctk.CTkButton = ctk.CTkButton(
            eval_frame, text="ROC Curve", state="disabled", command=self._show_roc
        )
        self.roc_btn.pack(side="left", padx=5)
        self.cm_btn: ctk.CTkButton = ctk.CTkButton(
            eval_frame, text="Confusion Matrix", state="disabled", command=self._show_cm
        )
        self.cm_btn.pack(side="left", padx=5)
        self.imp_btn: ctk.CTkButton = ctk.CTkButton(
            eval_frame, text="Feature Importance", state="disabled", command=self._show_imp
        )
        self.imp_btn.pack(side="left", padx=5)

    # ------------------------- EVENT HANDLERS -------------------------

    def _toggle_theme(self) -> None:
        ctk.set_appearance_mode("dark" if self.theme_switch.get() else "light")

    def _choose_file(self) -> None:
        path: str = filedialog.askopenfilename(filetypes=[("Excel", "*.xlsx")])
        if path:
            self.pipeline, self.x_test, self.y_test = train_model(path)
            self._render_form()
            self._enable_eval_buttons()

    # ------------------------- FORM RENDERING -------------------------

    def _render_form(self) -> None:
        for widget in self.scroll.winfo_children():
            widget.destroy()
        self.inputs.clear()

        field_defs: list[tuple[str, str, Union[str, Sequence[str]]]] = [
            ("Gender", CAT_COLS[0], ["Male", "Female"]),
            ("Senior Citizen", BINARY_COLS[0], ["Yes", "No"]),
            ("Partner", BINARY_COLS[1], ["Yes", "No"]),
            ("Dependents", BINARY_COLS[2], ["Yes", "No"]),
            ("Tenure Months", NUM_COLS[0], "int"),
            ("Phone Service", BINARY_COLS[3], ["Yes", "No"]),
            ("Multiple Lines", CAT_COLS[1], ["Yes", "No", "No phone service"]),
            ("Internet Service", CAT_COLS[2], ["No", "DSL", "Fiber optic"]),
            ("Online Security", BINARY_COLS[5], ["Yes", "No"]),
            ("Online Backup", BINARY_COLS[6], ["Yes", "No"]),
            ("Device Protection", BINARY_COLS[7], ["Yes", "No"]),
            ("Tech Support", BINARY_COLS[8], ["Yes", "No"]),
            ("Streaming TV", BINARY_COLS[9], ["Yes", "No"]),
            ("Streaming Movies", BINARY_COLS[10], ["Yes", "No"]),
            ("Contract", CAT_COLS[3], ["Month-to-month", "One year", "Two year"]),
            ("Paperless Billing", BINARY_COLS[4], ["Yes", "No"]),
            (
                "Payment Method",
                CAT_COLS[4],
                [
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                    "Electronic check",
                    "Mailed check",
                ],
            ),
            ("Monthly Charges", NUM_COLS[1], "float"),
            ("Total Charges", NUM_COLS[2], "float"),
        ]

        for label, key, spec in field_defs:
            row = ctk.CTkFrame(self.scroll)
            row.pack(fill="x", pady=4)
            ctk.CTkLabel(row, text=label).pack(side="left", padx=10)

            if spec in ("int", "float"):
                kind_str: str = cast(str, spec)
                def _make_validator(kind: str) -> Callable[[str], bool]:

                    def _num_valid(value: str) -> bool:
                        if value == "":
                            return True
                        if kind == "int":
                            return value.isdigit()
                        return value.replace(".", "", 1).isdigit()

                    return _num_valid

                vcmd = (self.register(_make_validator(kind_str)), "%P")
                entry = ctk.CTkEntry(row, validate="key", validatecommand=vcmd)
                entry.pack(side="right", fill="x", expand=True, padx=10)
                entry.bind("<KeyRelease>", lambda *_: self._validate_form())
                self.inputs[key] = entry
            else:
                values: Sequence[str] = cast(Sequence[str], spec)  # type: ignore
                opt = ctk.CTkOptionMenu(
                    row, values=list(values), command=lambda *_: self._validate_form()
                )
                opt.pack(side="right", fill="x", expand=True, padx=10)
                self.inputs[key] = opt

        self._validate_form()

    # ------------------------- VALIDATION -------------------------

    def _validate_form(self) -> None:
        defaults: bool = True
        for widget in self.inputs.values():
            if isinstance(widget, ctk.CTkEntry):
                if widget.get().strip():
                    defaults = False
            elif isinstance(widget, ctk.CTkOptionMenu):
                if widget.get() != widget.cget("values")[0]:
                    defaults = False
        self.reset_btn.configure(state="disabled" if defaults else "normal")

        num_ok: bool = all(self.inputs[col].get().strip() for col in NUM_COLS)
        self.predict_btn.configure(state="normal" if num_ok else "disabled")

    # ------------------------- RESET -------------------------

    def _reset_form(self) -> None:
        for widget in self.inputs.values():
            if isinstance(widget, ctk.CTkEntry):
                widget.delete(0, "end")
            elif isinstance(widget, ctk.CTkOptionMenu):
                widget.set(widget.cget("values")[0])
        self._validate_form()

    # ------------------------- PREDICTION -------------------------

    def _predict(self) -> None:
        if self.pipeline is None:
            messagebox.showerror("Error", "Please train or load a model first.")
            return

        raw: Dict[str, Any] = {}
        for key, widget in self.inputs.items():
            if isinstance(widget, ctk.CTkEntry):
                text: str = widget.get().strip()
                raw[key] = float(text) if text else 0.0
            else:  # dropdown
                raw[key] = widget.get()

        for bcol in BINARY_COLS:
            if bcol in raw:
                raw[bcol] = _BINARY_MAP.get(cast(str, raw[bcol]), 0)

        df_single: DataFrame = pd.DataFrame([raw])
        prob: float = float(self.pipeline.predict_proba(df_single)[0][1])
        pred: int = int(self.pipeline.predict(df_single)[0])
        messagebox.showinfo(
            "Prediction", f"Churn: {'Yes' if pred else 'No'}\nProbability: {prob:.2%}"
        )

    # ------------------------- EVALUATION VISUALS -------------------------

    def _enable_eval_buttons(self) -> None:
        if self.pipeline is not None and self.x_test is not None:
            for btn in (self.roc_btn, self.cm_btn, self.imp_btn):
                btn.configure(state="normal")

    # ---- helper to spawn CTk window with embedded Matplotlib figure ----

    def _spawn_plot_window(self, title: str, fig: Figure) -> None:
        win = ctk.CTkToplevel(self)
        win.title(title)
        win.geometry("700x550")

        # noinspection PyTypeChecker
        win.after_idle(win.focus_force)

        frame = ctk.CTkFrame(win)
        frame.pack(fill="both", expand=True, padx=10, pady=10)

        canvas = FigureCanvasTkAgg(fig, master=frame)  # type: ignore
        canvas.draw()  # type: ignore
        canvas.get_tk_widget().pack(fill="both", expand=True)  # type: ignore

    # ---- specific plot handlers ----

    def _show_roc(self) -> None:
        if self.pipeline is None or self.x_test is None or self.y_test is None:
            messagebox.showerror("Error", "No evaluation data available.")
            return
        y_prob = self.pipeline.predict_proba(self.x_test)[:, 1]
        fpr, tpr, _ = roc_curve(self.y_test, y_prob)
        roc_auc = auc(fpr, tpr)

        fig = Figure(figsize=(6, 4))
        ax = fig.add_subplot(111)
        ax.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})", linewidth=2)
        ax.plot([0, 1], [0, 1], linestyle="--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve – 20% Test Set")
        ax.legend()
        fig.tight_layout()

        self._spawn_plot_window("ROC Curve", fig)

    def _show_cm(self) -> None:
        if self.pipeline is None or self.x_test is None or self.y_test is None:
            messagebox.showerror("Error", "No evaluation data available.")
            return
        y_pred = self.pipeline.predict(self.x_test)
        cm = confusion_matrix(self.y_test, y_pred)

        fig = Figure(figsize=(4.8, 4.8))
        ax = fig.add_subplot(111)
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["No Churn", "Churn"])
        ax.set_yticklabels(["No Churn", "Churn"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j].item(), ha="center", va="center", color="black")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix – 20% Test Set")
        fig.tight_layout()

        self._spawn_plot_window("Confusion Matrix", fig)

    def _show_imp(self) -> None:
        if self.pipeline is None:
            messagebox.showerror("Error", "No evaluation data available.")
            return
        prep = self.pipeline.named_steps["prep"]
        feature_names = prep.get_feature_names_out()
        coeffs = self.pipeline.named_steps["clf"].coef_.flatten()
        idx = np.argsort(np.abs(coeffs))[-10:]

        fig = Figure(figsize=(6, 4.5))
        ax = fig.add_subplot(111)
        ax.barh(range(len(idx)), coeffs[idx])
        ax.set_yticks(range(len(idx)))
        ax.set_yticklabels(feature_names[idx])
        ax.axvline(0, color="black", linewidth=0.5)
        ax.set_xlabel("Coefficient (log‑odds)")
        ax.set_title("Top 10 Feature Coefficients – Churn Model")
        fig.tight_layout()

        self._spawn_plot_window("Feature Importance", fig)

# ---------------------------------------------------------------------------
# MAIN ENTRY POINT
# ---------------------------------------------------------------------------

def main() -> None:
    app = ChurnApp()
    app.mainloop()


if __name__ == "__main__":
    main()

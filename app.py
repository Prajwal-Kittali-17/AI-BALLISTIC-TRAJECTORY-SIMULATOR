"""Entry point for the Streamlit app.

Run:
    streamlit run app.py
"""

from ui.dashboard import run_dashboard


def main() -> None:
    run_dashboard()


if __name__ == "__main__":
    main()

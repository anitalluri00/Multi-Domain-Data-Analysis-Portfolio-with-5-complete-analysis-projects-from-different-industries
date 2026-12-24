import pandas as pd
import streamlit as st


def render_import_history(imports: list[dict[str, object]]) -> None:
    st.subheader("Dataset import history")
    if not imports:
        st.info("No dataset imports have been recorded.")
        return

    history = pd.DataFrame(imports)
    st.dataframe(
        history,
        column_config={
            "error_message": st.column_config.TextColumn("Error details", width="large"),
        },
        hide_index=True,
    )

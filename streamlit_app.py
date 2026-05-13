import json
import time
import urllib.error
import urllib.request
from urllib.parse import urlencode

import streamlit as st


st.set_page_config(page_title="Pneumonia App")

st.title("Pneumonia Detector App")
st.write("Simple app to test pneumonia detection model")

api_base_url = st.text_input("API URL", "http://127.0.0.1:8000")

predict_url = api_base_url + "/predict"
train_url = api_base_url + "/train"

uploaded_file = st.file_uploader("Upload Image")


def post_image(url, file_name, content_type, content):
    boundary = "----WebKitFormBoundary"
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="file"; filename="{file_name}"\r\n'.encode(),
        f"Content-Type: {content_type}\r\n\r\n".encode(),
        content,
        f"\r\n--{boundary}--\r\n".encode(),
    ])

    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )

    with urllib.request.urlopen(request) as response:
        return response.read().decode("utf-8")


def get_json(url):
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request) as response:
        return response.read().decode("utf-8")


def get_json_object(url):
    return json.loads(get_json(url))


def post_json_object(url):
    request = urllib.request.Request(url, method="POST")
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read().decode("utf-8"))


if "training_job_id" not in st.session_state:
    st.session_state.training_job_id = None

if "training_epochs" not in st.session_state:
    st.session_state.training_epochs = 5


def render_training_status():
    job_id = st.session_state.training_job_id

    if not job_id:
        return

    try:
        job = get_json_object(train_url + "/status/" + job_id)

        current_epoch = int(job.get("current_epoch", 0))
        total_epochs = int(job.get("epochs", st.session_state.training_epochs))
        progress = float(job.get("progress", 0))

        st.write("Training Status")
        st.progress(progress / 100)

        st.write("Epoch:", current_epoch, "/", total_epochs)
        st.write("Message:", job.get("message"))

        if job.get("status") == "running":
            if st.button("Cancel training", key="cancel_training_button"):
                try:
                    post_json_object(train_url + "/cancel/" + job_id)
                    st.rerun()
                except Exception as e:
                    st.error("Error: " + str(e))

        if job.get("status") == "completed":
            st.success("Done")
            st.write(job)
            st.session_state.training_job_id = None

        elif job.get("status") == "cancelled":
            st.warning("Training cancelled")
            st.write(job)
            st.session_state.training_job_id = None

        elif job.get("status") == "failed":
            st.error("Failed")
            st.session_state.training_job_id = None

        else:
            time.sleep(1)
            st.rerun()

    except Exception as e:
        st.error("Error: " + str(e))
        st.session_state.training_job_id = None


if uploaded_file is not None:
    if st.button("Send"):
        try:
            res = post_image(
                predict_url,
                uploaded_file.name,
                uploaded_file.type,
                uploaded_file.getvalue(),
            )

            try:
                st.json(json.loads(res))
            except:
                st.write(res)

        except Exception as e:
            st.error("Error: " + str(e))


render_training_status()


st.write("---")
st.write("Train Model")

epochs = st.number_input("Epochs", min_value=1, max_value=100, value=5)
st.session_state.training_epochs = epochs

if st.button("Start Training"):
    try:
        res = get_json_object(train_url + "?" + urlencode({"epochs": epochs}))
        job_id = res.get("job_id")

        if job_id:
            st.session_state.training_job_id = job_id
            st.rerun()
        else:
            st.error("Could not start")

    except Exception as e:
        st.error("Error: " + str(e))
FROM python:3.14

WORKDIR /code

COPY ./requirements.txt /code/requirements.txt

RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

COPY ./fastapi /code/fastapi
COPY ./models /code/models

CMD ["fastapi", "run", "fastapi/app.py", "--port", "80"]
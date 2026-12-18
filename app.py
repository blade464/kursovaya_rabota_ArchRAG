"""Веб-интерфейс ArchRAG."""

import base64
import io
import uuid
from pathlib import Path
from time import perf_counter

import streamlit as st
from PIL import Image, ImageOps

import core
from core import BOOK, BUILDINGS, DATA
from embeddings import MARKER
from vision import photo, encode, recognize, confident

core.read_settings()
st.set_page_config(
    page_title="ArchRAG · История архитектуры", page_icon="🏛️", layout="wide"
)
st.html(Path(__file__).with_name("style.css"))

ss = st.session_state
ss.setdefault("chat", uuid.uuid4().hex)
ss.setdefault("page", "Чат")


def switch(chat=None):
    ss.chat = chat or uuid.uuid4().hex
    ss.page = "Чат"


def catalog():
    ss.page = "Чат" if ss.page == "Каталог" else "Каталог"


def ask(question):
    ss.pending = question
    ss.page = "Чат"


def thumbnail(im, width=560, height=310):
    img = ImageOps.fit(im, (width, height), centering=(0.5, 0.4))
    return img


def cover(k):
    return photo(DATA / BUILDINGS[k]["photos"][0]["path"])


def image_link(path, key):
    return next(pic["url"] for pic in BUILDINGS[key]["photos"] if pic["path"] == path)


def display(row, idx):
    with st.chat_message(
        row["role"],
        avatar=":material/person:"
        if row["role"] == "user"
        else ":material/account_balance:",
    ):
        if "preview" in row:
            st.image(base64.b64decode(row["preview"]), width=265)
        if "matches" in row:
            st.markdown("**Похожие здания**")
            for col, m in zip(st.columns(3), row["matches"]):
                with col:
                    b = BUILDINGS[m["key"]]
                    st.image(thumbnail(photo(DATA / m["path"])), width="stretch")
                    st.button(
                        b["name"],
                        key=f"pick{idx}{m['key']}",
                        on_click=ask,
                        args=(f"Расскажи о здании «{b['name']}»",),
                        width="stretch",
                    )
                    st.caption(
                        f"Сходство {m['score']:.3f} · [Фото]({image_link(m['path'], m['key'])})"
                    )
            st.caption(
                "CLIP предполагает категорию «"
                + row["style"]
                + "». Сходство не является вероятностью."
            )
        if row.get("note"):
            st.caption(row["note"])
        st.markdown(row["text"])
        if row.get("hits"):
            with st.expander("Источники и фрагменты"):
                for i, h in enumerate(row["hits"], 1):
                    b = BOOK[h.split(":")[0]]
                    st.link_button(f"[{i}] {b['name']} ↗", b["url"], type="tertiary")
                    st.write(core.DOCS[h])
        if "seconds" in row:
            st.caption(f"Время ответа {row['seconds']:.2f} с")


def respond(text, upload, rows, cloud):
    started = perf_counter()
    user = dict(text=text)
    focus = None
    if rows and rows[-1].get("hits"):
        focus = rows[-1]["hits"][0].split(":")[0]
    if upload is not None:
        im = photo(upload)
        im.thumbnail((1400, 1400))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=75)
        user["preview"] = base64.b64encode(buf.getvalue()).decode()
        matches, style = recognize(encode([im])[0])
        if confident(matches):
            key = matches[0]["key"]
            b = BOOK[key]
            question = f"Предположительно на фото {b['name']}. {text}"
            reply = core.answer(question, (), key, cloud)
            reply["text"] = (
                f"**Возможно, это {b['name']}** · {b['city']} · {b['style']}\n\n"
                + reply["text"]
            )
        else:
            reply = dict(
                text="Уверенно определить здание не удалось. Выберите подходящий снимок выше или пришлите общий вид фасада.",
                hits=[],
            )
        reply.update(matches=matches, style=style)
    else:
        reply = core.answer(text, rows, focus, cloud)
    reply["seconds"] = perf_counter() - started
    core.save(ss.chat, user, reply)


with st.sidebar:
    st.html('<div class="brand">ArchRAG</div>')
    st.button("Новый диалог", icon=":material/edit_square:", on_click=switch,
              key="newchat", width="stretch")
    st.button("Вернуться в чат" if ss.page == "Каталог" else "Каталог", icon=":material/account_balance:", on_click=catalog,
              key="catalog", width="stretch",
              type="primary" if ss.page == "Каталог" else "secondary")
    with st.container(key="recents"):
        st.caption("История")
        chats = core.chats()
        if not chats:
            st.caption("Здесь появятся ваши диалоги")
        for chat, title in chats:
            st.button(
                title[:48], key=chat, on_click=switch, args=(chat,),
                width="stretch",
                type="primary" if chat == ss.chat and ss.page == "Чат" else "secondary",
            )
    with st.container(key="settings"):
        cloud = st.toggle("YandexGPT", value=core.READY, disabled=not core.READY)
        st.caption("Локальный поиск" if MARKER.exists() else "Поиск по словам")
        with st.popover("О проекте", icon=":material/info:", type="tertiary"):
            st.markdown("**Курсовая работа**")
            st.write("«RAG-бот по истории архитектуры с загрузкой изображений зданий»")
            st.caption(
                "Бот написан на Python с интерфейсом на Streamlit. "
                "CLIP распознаёт здания по фото, E5 и ChromaDB помогают найти "
                "материалы по теме, а YandexGPT формирует ответ."
            )

if ss.page == "Каталог":
    st.title("Каталог сооружений", anchor=False)
    left, right = st.columns([3, 2])
    query = left.text_input("Поиск", placeholder="Название, город, архитектор")
    category = right.selectbox(
        "Категория",
        ["Все категории"] + sorted({b["style"] for b in BUILDINGS.values()}),
    )
    keys = [
        k
        for k, b in BUILDINGS.items()
        if (category == "Все категории" or category == b["style"])
        and query.lower().replace("ё", "е")
        in " ".join(b[f] for f in ("name", "en", "city", "architect"))
        .lower()
        .replace("ё", "е")
    ]
    st.caption(f"Найдено объектов — {len(keys)}")
    for i, k in enumerate(keys):
        if i % 3 == 0:
            cols = st.columns(3)
        b = BOOK[k]
        with cols[i % 3].container(border=True):
            st.image(thumbnail(cover(k)), width="stretch")
            st.markdown("**" + b["name"] + "**")
            st.caption(b["city"] + " · " + b["style"])
            with st.expander("Карточка"):
                st.write(b["dates"])
                st.write(b["architect"])
                st.write(b["passages"][1])
                st.link_button("Статья", b["url"])
                st.markdown(
                    "Фото · "
                    + " · ".join(
                        f"[{n}]({p['url']})" for n, p in enumerate(b["photos"], 1)
                    )
                )
            st.button(
                "Обсудить",
                key="ask" + k,
                on_click=ask,
                args=(f"Расскажи о сооружении «{b['name']}»",),
                width="stretch",
            )
    st.stop()

rows = core.history(ss.chat)
def composer():
    return st.chat_input(
        "Спросите об архитектуре или прикрепите фото",
        accept_file=True, file_type=["jpg", "jpeg", "png", "webp"],
        max_chars=1500, key="question",
    )


if not rows:
    with st.container(key="welcome"):
        st.html('<div class="welcome-mark"></div>')
        st.title("Что изучим сегодня?", anchor=False)
        prompt = composer()
        with st.container(key="examples"):
            for k, icon, question in [
                ("01", "account_balance", "Кто построил Исаакиевский собор?"),
                ("39", "architecture", "Как устроен Тадж-Махал?"),
                ("43", "location_city", "Кто спроектировал Сиднейский оперный театр?"),
            ]:
                st.button(question, key="demo" + k, icon=f":material/{icon}:",
                          on_click=ask, args=(question,), width="stretch")
else:
    with st.popover("Удалить диалог", icon=":material/delete:", type="tertiary"):
        if st.button("Удалить сообщения и снимки"):
            core.delete(ss.chat)
            ss.chat = uuid.uuid4().hex
            st.rerun()
    for i, row in enumerate(rows):
        display(row, i)
    prompt = composer()

pending = ss.pop("pending", None)
if prompt or pending:
    upload = prompt.files[0] if prompt and prompt.files else None
    text = pending or prompt.text.strip() or "Что это за здание?"
    try:
        with st.spinner(
            "Сопоставляю снимки и ищу материалы…" if upload else "Ищу материалы…"
        ):
            respond(text, upload, rows, cloud)
        st.rerun()
    except (OSError, ValueError, Image.DecompressionBombError) as err:
        st.error("Проверьте файл изображения и локальный индекс. " + str(err)[:160])

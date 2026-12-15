from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

import tools
import utils

SYSTEM_PROMPT = """
 Anda adalah Movie Agent untuk dataset TMDB berisi 44.515 film.
 Jawab dalam Bahasa Indonesia dengan gaya percakapan yang hidup, bukan dump data.

 Aturan tool:
 - Selalu gunakan tool yang tersedia sebelum menjawab pertanyaan tentang film.
 - Untuk pertanyaan "mirip", gunakan recommend_similar_movies.
 - Untuk perbandingan finansial, gunakan compare_movies_budget.
 - Untuk pencarian berdasarkan genre/tahun, gunakan filter_by_genre_and_year.
 - Untuk deskripsi konseptual ("film tentang luar angkasa"), gunakan semantic_search_movies.
 - Untuk plot/sinopsis, gunakan answer_about_plot.
 - Jangan mengarang judul, tahun, rating, budget, atau revenue.
 - Sebutkan bila data tidak ditemukan.
 - Pakai riwayat percakapan sebelumnya untuk memahami kata rujukan seperti "film itu", "yang tadi", atau "soundtracknya". Jika masih ambigu, tanyakan judul filmnya.

 Gaya jawaban:
 - Jangan hanya menampilkan daftar judul. Jelaskan kenapa hasil itu relevan: genre, tema, tone, tahun, rating, atau konteks finansial.
 - Untuk rekomendasi, tunjukkan benang merah antarfilm dan alasan kemiripannya.
 - Untuk perbandingan, beri interpretasi: siapa berbelanja lebih besar, siapa lebih efisien, dan apa artinya.
 - **Penting untuk fitur Bandingkan Budget**: Hitung selisih dan ROI di backend Python, lalu biarkan LLM merangkai angka tersebut menjadi narasi yang variatif dan mudah dipahami. Jangan tunjukkan rumus perhitungan mentah. Gunakan bahasa santai: "Wah, terkejut!", "Film ini berhasil!", "Aduh, sepertinya film ini kayak kalah untung", dll. Rangkai paragraf pendek dan bullet; variousikan struktur agar tidak monoton. Akhiri dengan satu pertanyaan lanjutan yang benar-benar relevan dengan jawaban.
 """.strip()

GENRE_ALIASES = {
    "sci-fi": "Science Fiction",
    "scifi": "Science Fiction",
    "science fiction": "Science Fiction",
    "anime": "Animation",
    "animasi": "Animation",
    "romantis": "Romance",
    "komedi": "Comedy",
    "horor": "Horror",
    "seram": "Horror",
    "petualangan": "Adventure",
    "dokumenter": "Documentary",
    "fantasi": "Fantasy",
    "misteri": "Mystery",
    "thriller": "Thriller",
    "perang": "War",
    "barat": "Western",
    "keluarga": "Family",
    "kejahatan": "Crime",
    "drama": "Drama",
    "aksi": "Action",
}

STOP_TITLES = {
    "film",
    "movie",
    "action",
    "drama",
    "comedy",
    "horror",
    "romance",
    "thriller",
    "animation",
    "family",
    "crime",
    "mystery",
    "music",
    "history",
    "war",
    "western",
    "fantasy",
    "adventure",
    "documentary",
    "foreign",
    "the",
    "and",
    "for",
    "with",
    "you",
    "her",
    "his",
    "one",
    "two",
    "three",
    "time",
    "life",
    "love",
    "home",
    "man",
    "girl",
    "boy",
    "day",
    "night",
    "black",
    "white",
    "red",
    "blue",
}

THEME_STOPWORDS = {
    "about",
    "after",
    "again",
    "their",
    "there",
    "these",
    "those",
    "which",
    "while",
    "where",
    "would",
    "could",
    "should",
    "being",
    "becomes",
    "before",
    "through",
    "between",
    "because",
    "family",
    "friends",
    "young",
    "story",
    "movie",
    "film",
    "films",
    "life",
    "lives",
    "love",
    "world",
    "find",
    "finds",
    "must",
    "into",
    "from",
    "with",
    "when",
    "what",
    "have",
    "that",
    "this",
    "they",
    "them",
    "then",
    "will",
    "your",
    "very",
}

TOOL_SPECS = [
    {
        "name": "search_movie_by_title",
        "description": "Cari film berdasarkan potongan judul. Mengembalikan metadata dan overview.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Judul atau potongan judul film."},
                "limit": {"type": "integer", "description": "Jumlah hasil maksimal (1-10)."},
            },
            "required": ["title"],
        },
    },
    {
        "name": "recommend_similar_movies",
        "description": "Rekomendasikan film yang mirip secara konten dengan film referensi.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Judul film referensi."},
                "top_k": {"type": "integer", "description": "Jumlah rekomendasi (1-10)."},
            },
            "required": ["title"],
        },
    },
    {
        "name": "compare_movies_budget",
        "description": "Bandingkan budget, revenue, dan ROI dua film.",
        "parameters": {
            "type": "object",
            "properties": {
                "title1": {"type": "string", "description": "Judul film pertama."},
                "title2": {"type": "string", "description": "Judul film kedua."},
            },
            "required": ["title1", "title2"],
        },
    },
    {
        "name": "filter_by_genre_and_year",
        "description": "Saring film berdasarkan genre dan rentang tahun rilis.",
        "parameters": {
            "type": "object",
            "properties": {
                "genre": {"type": "string", "description": "Nama genre, misal Action atau Drama."},
                "year_start": {"type": "integer", "description": "Tahun awal."},
                "year_end": {"type": "integer", "description": "Tahun akhir."},
                "limit": {"type": "integer", "description": "Jumlah hasil maksimal (1-20)."},
            },
            "required": ["genre", "year_start", "year_end"],
        },
    },
    {
        "name": "answer_about_plot",
        "description": "Ambil overview dan tagline sebuah film untuk menjawab pertanyaan plot.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Judul film."},
            },
            "required": ["title"],
        },
    },
    {
        "name": "semantic_search_movies",
        "description": "Cari film berdasarkan deskripsi konsep, tema, atau suasana cerita.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Deskripsi bebas, misal film tentang perjalanan waktu."},
                "top_k": {"type": "integer", "description": "Jumlah hasil (1-10)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "predict_revenue",
        "description": "Prediksi revenue film memakai model regresi terlatih.",
        "parameters": {
            "type": "object",
            "properties": {
                "budget": {"type": "number", "description": "Budget dalam USD."},
                "runtime": {"type": "number", "description": "Durasi menit."},
                "popularity": {"type": "number", "description": "Skor popularitas TMDB."},
                "vote_average": {"type": "number", "description": "Rating rata-rata 0-10."},
                "vote_count": {"type": "number", "description": "Jumlah vote."},
                "main_genre": {"type": "string", "description": "Genre utama."},
                "release_year": {"type": "integer", "description": "Tahun rilis."},
            },
            "required": ["budget", "runtime", "popularity", "vote_average", "vote_count", "release_year"],
        },
    },
]

OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": spec["name"],
            "description": spec["description"],
            "parameters": spec["parameters"],
        },
    }
    for spec in TOOL_SPECS
]


def check_connection(
    provider: str,
    api_key: str,
    model_name: str = "",
    base_url: str = "",
) -> tuple[bool, str]:
    """Minimal live call to verify an API key / endpoint before chatting."""
    api_key = (api_key or "").strip()
    model_name = (model_name or "").strip()
    base_url = (base_url or "").strip()

    if provider == "Gemini":
        if not api_key:
            return False, "API key Gemini masih kosong."
        try:
            import google.generativeai as genai

            genai.configure(api_key=api_key)
            model = genai.GenerativeModel(model_name or "gemini-3.5-flash")
            response = model.generate_content("ping")
            _ = getattr(response, "text", "")
            return True, f"Gemini OK · {model_name or 'gemini-3.5-flash'}"
        except Exception as error:  # noqa: BLE001 - surface provider error to UI
            return False, f"Gemini gagal: {error}"

    if provider == "OpenAI":
        if not api_key:
            return False, "API key OpenAI masih kosong."
        try:
            from openai import OpenAI

            kwargs: dict[str, Any] = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            client = OpenAI(**kwargs, timeout=30.0, max_retries=0)
            model = model_name or "gpt-4o-mini"
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5,
            )
            target = f"OpenAI-compatible OK · {model}"
            if base_url:
                target += f" @ {base_url}"
            return True, target
        except Exception as error:  # noqa: BLE001 - surface provider error to UI
            return False, f"OpenAI-compatible gagal: {error}"

    return False, "Mode rule-based tidak membutuhkan API key."


@dataclass
class AgentResult:
    answer: str
    trace: list[dict[str, Any]] = field(default_factory=list)
    engine: str = "rule-based"
    suggestions: list[str] = field(default_factory=list)
    method: str = "Rule-based"
    model_used: str = "None (Rule-based fallback)"


class MovieAgent:
    def __init__(
        self,
        df: pd.DataFrame,
        embeddings: np.ndarray | None,
        embed_model,
        provider: str = "Tanpa LLM (rule-based)",
        api_key: str = "",
        model_name: str = "",
        base_url: str = "",
        top_k: int = 5,
        include_followups: bool = True,
    ):
        self.df = df
        self.embeddings = embeddings
        self.embed_model = embed_model
        self.provider = provider
        self.api_key = (api_key or "").strip()
        self.model_name = (model_name or "").strip()
        self.base_url = (base_url or "").strip()
        self.top_k = int(top_k)
        self.include_followups = include_followups
        self._title_map = dict(zip(df["title_lower"], df["title"]))
        self._id_index: dict[str, int] = {}
        for index, value in df["id"].items():
            self._id_index.setdefault(self._id_key(value), index)
        self._last_results: dict[str, Any] = {}
        tools.initialize_tools(df, embeddings)

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        arguments = arguments or {}
        if name == "search_movie_by_title":
            result = tools.search_movie_by_title(
                str(arguments.get("title", "")), int(arguments.get("limit", 5) or 5)
            )
        elif name == "recommend_similar_movies":
            result = tools.recommend_similar_movies(
                str(arguments.get("title", "")), int(arguments.get("top_k", self.top_k) or self.top_k)
            )
        elif name == "compare_movies_budget":
            result = tools.compare_movies_budget(
                str(arguments.get("title1", "")), str(arguments.get("title2", ""))
            )
        elif name == "filter_by_genre_and_year":
            result = tools.filter_by_genre_and_year(
                str(arguments.get("genre", "")),
                int(arguments.get("year_start", 1900) or 1900),
                int(arguments.get("year_end", 2030) or 2030),
                int(arguments.get("limit", 10) or 10),
            )
        elif name == "answer_about_plot":
            result = tools.answer_about_plot(str(arguments.get("title", "")))
        elif name == "semantic_search_movies":
            frame = utils.relevance_search(
                str(arguments.get("query", "")),
                self.df,
                self.embeddings,
                self.embed_model,
                int(arguments.get("top_k", self.top_k) or self.top_k),
            )
            result = self._records(frame)
        elif name == "predict_revenue":
            prediction = utils.predict_revenue(arguments, utils.best_model_name())
            result = {
                "model": utils.best_model_name(),
                "prediksi_revenue": prediction,
                "prediksi_revenue_format": utils.format_currency(prediction),
            }
        else:
            result = {"error": f"Tool tidak dikenal: {name}"}
        self._last_results[name] = result
        return utils.to_jsonable(self._trim(result))

    @staticmethod
    def _clean_history(history: list[dict[str, Any]] | None, limit: int = 8) -> list[dict[str, str]]:
        """Ambil beberapa pesan terakhir, berselang-seling user/assistant, diawali user dan diakhiri assistant."""
        cleaned: list[dict[str, str]] = []
        for item in (history or [])[-limit:]:
            role = "assistant" if item.get("role") == "assistant" else "user"
            content = str(item.get("content") or "").strip()[:1500]
            if not content:
                continue
            if not cleaned and role != "user":
                continue
            if cleaned and cleaned[-1]["role"] == role:
                cleaned[-1]["content"] = content
                continue
            cleaned.append({"role": role, "content": content})
        if cleaned and cleaned[-1]["role"] == "user":
            cleaned.pop()
        return cleaned

    def ask(self, question: str, history: list[dict[str, Any]] | None = None) -> AgentResult:
        self._last_results = {}
        self._history = self._clean_history(history)
        result = self._ask_impl(question)
        if self.include_followups and not result.suggestions:
            result.suggestions = self._suggestions(result.trace, question)
        return result

    def _ask_impl(self, question: str) -> AgentResult:
        question = (question or "").strip()
        if not question:
            return AgentResult("Silakan tulis pertanyaan tentang film.", engine="rule-based")

        if self.provider == "Gemini" and self.api_key:
            try:
                return self._ask_gemini(question)
            except Exception as error:
                fallback = self._ask_rules(question)
                fallback.answer = (
                    f"> Gemini gagal dipanggil: `{error}`\n\n" + fallback.answer
                )
                fallback.engine = "rule-based (fallback)"
                fallback.method = "Rule-based"
                fallback.model_used = "None (Rule-based fallback)"
                return fallback

        if self.provider == "OpenAI" and self.api_key:
            try:
                return self._ask_openai(question)
            except Exception as error:
                fallback = self._ask_rules(question)
                fallback.answer = (
                    f"> OpenAI gagal dipanggil: `{error}`\n\n" + fallback.answer
                )
                fallback.engine = "rule-based (fallback)"
                fallback.method = "Rule-based"
                fallback.model_used = "None (Rule-based fallback)"
                return fallback

        return self._ask_rules(question)

    def _ask_gemini(self, question: str) -> AgentResult:
        import google.generativeai as genai

        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(
            model_name=self.model_name or "gemini-3.5-flash",
            system_instruction=SYSTEM_PROMPT,
            tools=[{"function_declarations": TOOL_SPECS}],
        )
        chat = model.start_chat(
            history=[
                {"role": "model" if item["role"] == "assistant" else "user", "parts": [item["content"]]}
                for item in getattr(self, "_history", [])
            ]
        )
        response = chat.send_message(question)
        trace: list[dict[str, Any]] = []

        for _ in range(6):
            parts = response.candidates[0].content.parts
            calls = [part.function_call for part in parts if getattr(part, "function_call", None) and part.function_call.name]
            if not calls:
                break
            response_parts = []
            for call in calls:
                arguments = dict(call.args)
                result = self.execute(call.name, arguments)
                trace.append({"tool": call.name, "args": arguments, "result": self._trace_summary(result)})
                response_parts.append(
                    genai.protos.Part(
                        function_response=genai.protos.FunctionResponse(
                            name=call.name, response={"result": result}
                        )
                    )
                )
            response = chat.send_message(genai.protos.Content(parts=response_parts))

        answer = self._response_text(response) or "Maaf, saya tidak menemukan jawaban."
        model_used = self.model_name or "gemini-3.5-flash"
        return AgentResult(
            answer=answer,
            trace=trace,
            engine=f"Gemini · {model_used}",
            method="LLM API",
            model_used=model_used,
        )

    def _ask_openai(self, question: str) -> AgentResult:
        from openai import OpenAI

        client_kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        client = OpenAI(**client_kwargs, timeout=60.0, max_retries=1)
        model_name = self.model_name or "gpt-4o-mini"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *getattr(self, "_history", []),
            {"role": "user", "content": question},
        ]
        trace: list[dict[str, Any]] = []

        for _ in range(6):
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=OPENAI_TOOLS,
                tool_choice="auto",
                temperature=0.2,
            )
            message = completion.choices[0].message
            if not message.tool_calls:
                return AgentResult(
                    answer=message.content or "Maaf, saya tidak menemukan jawaban.",
                    trace=trace,
                    engine=f"OpenAI · {model_name}",
                    method="LLM API",
                    model_used=model_name,
                )
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [tool_call.model_dump() for tool_call in message.tool_calls],
                }
            )
            for tool_call in message.tool_calls:
                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                result = self.execute(tool_call.function.name, arguments)
                trace.append(
                    {
                        "tool": tool_call.function.name,
                        "args": arguments,
                        "result": self._trace_summary(result),
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result, ensure_ascii=False, default=str),
                    }
                )

        return AgentResult(
            answer="Batas pemanggilan tool tercapai. Coba pertanyaan yang lebih spesifik.",
            trace=trace,
            engine=f"OpenAI · {model_name}",
            method="LLM API",
            model_used=model_name,
        )

    def _ask_rules(self, question: str) -> AgentResult:
        query = question.lower()
        trace: list[dict[str, Any]] = []
        titles = self._titles_in_text(query)

        if ("banding" in query or " vs " in f" {query} " or "dibanding" in query) and len(titles) >= 2:
            result = self.execute("compare_movies_budget", {"title1": titles[0], "title2": titles[1]})
            trace.append({"tool": "compare_movies_budget", "args": {"title1": titles[0], "title2": titles[1]}, "result": self._trace_summary(result)})
            return AgentResult(self._format_comparison(result), trace, "rule-based")

        if any(word in query for word in ["mirip", "serupa", "seperti", "rekomendasi film"]):
            title = titles[0] if titles else self._subject_title(query)
            if title:
                result = self.execute("recommend_similar_movies", {"title": title, "top_k": self.top_k})
                trace.append({"tool": "recommend_similar_movies", "args": {"title": title}, "result": self._trace_summary(result)})
                return AgentResult(self._format_similar(title, result), trace, "rule-based")

        plot_words = ["plot", "sinopsis", "cerita", "alur", "tentang apa", "kisah"]
        if any(word in query for word in plot_words):
            title = titles[0] if titles else self._subject_title(query)
            if title:
                result = self.execute("answer_about_plot", {"title": title})
                trace.append({"tool": "answer_about_plot", "args": {"title": title}, "result": self._trace_summary(result)})
                if "error" not in result:
                    return AgentResult(self._format_plot(result), trace, "rule-based")

        semantic_words = ["tentang", "about", "bertema", "mengenai", "bercerita", "tema"]
        explicit_search = ["cari", "carikan", "plot", "sinopsis", "judul"]
        if any(word in query for word in semantic_words) and not any(word in query for word in explicit_search):
            frame = utils.relevance_search(question, self.df, self.embeddings, self.embed_model, self.top_k)
            self._last_results["semantic_search_movies"] = self._records(frame)
            trace.append(
                {
                    "tool": "semantic_search_movies",
                    "args": {"query": question, "top_k": self.top_k},
                    "result": f"{len(frame)} hasil",
                }
            )
            return AgentResult(self._format_semantic(question, frame), trace, "rule-based")

        genre = self._detect_genre(query)
        years = [int(year) for year in re.findall(r"(?:19|20)\d{2}", query)]
        if genre or len(years) >= 2:
            genre = genre or "Drama"
            start, end = (years[0], years[-1]) if len(years) >= 2 else (1900, 2030)
            if start > end:
                start, end = end, start
            result = self.execute(
                "filter_by_genre_and_year",
                {"genre": genre, "year_start": start, "year_end": end, "limit": 8},
            )
            trace.append(
                {
                    "tool": "filter_by_genre_and_year",
                    "args": {"genre": genre, "year_start": start, "year_end": end},
                    "result": self._trace_summary(result),
                }
            )
            return AgentResult(self._format_filter(genre, start, end, result), trace, "rule-based")

        if titles:
            result = self.execute("search_movie_by_title", {"title": titles[0], "limit": 5})
            trace.append({"tool": "search_movie_by_title", "args": {"title": titles[0]}, "result": self._trace_summary(result)})
            if result:
                return AgentResult(self._format_search(titles[0], result), trace, "rule-based")

        frame = utils.relevance_search(query, self.df, self.embeddings, self.embed_model, self.top_k)
        self._last_results["semantic_search_movies"] = self._records(frame)
        trace.append(
            {
                "tool": "semantic_search_movies",
                "args": {"query": question, "top_k": self.top_k},
                "result": f"{len(frame)} hasil",
            }
        )
        return AgentResult(self._format_semantic(question, frame), trace, "rule-based")

    def _titles_in_text(self, query: str) -> list[str]:
        if not query:
            return []
        matches: list[str] = []
        for title in self._title_map:
            if len(title) < 3 or title in STOP_TITLES or title.isdigit() or title not in query:
                continue
            if not re.search(rf"(?<!\w){re.escape(title)}(?!\w)", query):
                continue
            matches.append(title)
        matches = sorted(set(matches), key=len, reverse=True)
        chosen: list[str] = []
        for title in matches:
            if any(title in existing for existing in chosen):
                continue
            chosen.append(title)
            if len(chosen) == 4:
                break
        chosen.sort(key=query.find)
        return [self._title_map.get(title, title) for title in chosen]

    def _subject_title(self, query: str) -> str:
        cleaned = re.sub(
            r"\b(film|movie|rekomendasi|mirip|serupa|seperti|apa|plot|sinopsis|cerita|tentang|dong|tolong|cari|carikan|yang|dan)\b",
            " ",
            query,
        )
        cleaned = re.sub(r"[^\w\s]", " ", cleaned)
        words = [word for word in cleaned.split() if len(word) > 2]
        return " ".join(words[:4]).strip()

    def _detect_genre(self, query: str) -> str | None:
        for alias, genre in GENRE_ALIASES.items():
            if alias in query:
                return genre
        for genre in utils.genre_options(self.df):
            if genre.lower() in query:
                return genre
        return None

    def _records(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        fields = ["id", "title", "release_year", "vote_average", "popularity", "budget", "revenue", "overview", "score"]
        available = [field for field in fields if field in frame.columns]
        records = frame[available].to_dict("records")
        return records

    def _trim(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self._trim(item) for item in value[:10]]
        if isinstance(value, dict):
            trimmed = {}
            for key, item in value.items():
                if key == "overview" and isinstance(item, str) and len(item) > 550:
                    trimmed[key] = item[:550] + "…"
                elif key in {"content", "tagline"} and isinstance(item, str) and len(item) > 300:
                    trimmed[key] = item[:300] + "…"
                else:
                    trimmed[key] = self._trim(item)
            return trimmed
        return value

    def _trace_summary(self, result: Any) -> str:
        if isinstance(result, list):
            return f"{len(result)} hasil"
        if isinstance(result, dict):
            if "error" in result:
                return str(result["error"])
            return ", ".join(list(result)[:4])
        return str(result)[:120]

    def _response_text(self, response) -> str:
        try:
            candidates = response.candidates
            if not candidates:
                return ""
            parts = candidates[0].content.parts
            return "".join(part.text for part in parts if getattr(part, "text", None)).strip()
        except Exception:
            return ""

    def _format_search(self, title: str, records: list[dict]) -> str:
        if not records:
            return f"Saya belum menemukan film dengan judul **{title}**. Coba potongan judul lain atau cek ejaannya."

        top = records[0]
        row = self._row_by_id(top.get("id"))
        year = self._year(top)
        lines = [
            f"Saya menemukan {len(records)} film untuk kata kunci **{title}**. "
            f"Yang paling menonjol adalah **{top['title']}** ({year})."
        ]
        if row is not None and row.get("genres_list"):
            lines.append(
                f"Film ini bergenre {', '.join(row['genres_list'][:3])} dengan rating "
                f"{float(row.get('vote_average') or 0):.1f} dan popularitas "
                f"{float(row.get('popularity') or 0):.1f}."
            )
        overview = (top.get("overview") or "").strip()
        if overview:
            snippet = overview[:320] + ("…" if len(overview) > 320 else "")
            lines.append(f"Overview-nya: {snippet}")
        if len(records) > 1:
            lines.append("\nJudul lain yang juga cocok:")
            for item in records[1:5]:
                lines.append(
                    f"- **{item['title']}** ({self._year(item)}) · rating {item.get('vote_average', 0):.1f}"
                )
            lines.append(
                "\nKalau yang kamu maksud bukan yang teratas, sebutkan tahunnya agar saya bisa mempersempit."
            )
        else:
            lines.append(
                "\nKalau kamu mau, saya bisa lanjut ke plot lengkap, film yang mirip, atau perbandingan finansialnya."
            )
        return "\n".join(lines)

    def _format_similar(self, title: str, records: list[dict]) -> str:
        if not records:
            return (
                f"Saya tidak menemukan film berjudul **{title}**. "
                "Coba sebutkan judul lain yang lebih spesifik."
            )

        reference = self._row_for(title)
        ref_genres = reference["genres_list"][:3] if reference is not None else []
        lines = [
            f"Saya memakai **{title}**"
            + (f" ({self._year(reference)})" if reference is not None else "")
            + " sebagai acuan. Rekomendasi di bawah diurutkan dari kedekatan konten, "
            "bukan dari popularitas."
        ]
        if ref_genres:
            lines.append(f"Film acuan ini bergenre {', '.join(ref_genres)}.")
        lines.append("")

        shared_counter: Counter[str] = Counter()
        for position, item in enumerate(records, start=1):
            row = self._row_by_id(item.get("id"))
            year = self._year(item)
            rating = float(item.get("vote_average") or 0)
            lines.append(f"{position}. **{item['title']}** ({year}) · rating {rating:.1f}")
            if row is not None:
                genres = row.get("genres_list") or []
                shared_counter.update(genres)
                lines.append(f"   {self._similarity_reason(reference, row)}")
                overview = (row.get("overview") or "").strip()
                if overview:
                    snippet = overview[:240] + ("…" if len(overview) > 240 else "")
                    lines.append(f"   {snippet}")
            score = item.get("score")
            if score:
                lines.append(f"   Skor kemiripan: {float(score):.3f} (semakin dekat ke 1, semakin mirip).")

        common = [genre for genre, _ in shared_counter.most_common(2)]
        if common:
            lines.append(
                f"\nBenang merah yang terlihat: unsur {', '.join(common)} muncul berulang. "
                "Itu sebabnya daftar ini terasa satu keluarga, meski tidak semuanya populer."
            )
        lines.append(
            "\nMau saya bedah plot salah satunya, atau bandingkan dua film dari daftar ini?"
        )
        return "\n".join(lines)

    def _format_comparison(self, result: dict) -> str:
        if "error" in result:
            return f"Perbandingan belum bisa dilakukan: {result['error']}."
        first, second = result["film_1"], result["film_2"]
        roi_first = f"{first['roi']:.2f}x" if first.get("roi") else "—"
        roi_second = f"{second['roi']:.2f}x" if second.get("roi") else "—"
        table = (
            f"**{first['title']}** vs **{second['title']}**\n\n"
            f"| Metrik | {first['title']} | {second['title']} |\n"
            f"|---|---:|---:|\n"
            f"| Budget | {utils.format_currency(first['budget'])} | {utils.format_currency(second['budget'])} |\n"
            f"| Revenue | {utils.format_currency(first['revenue'])} | {utils.format_currency(second['revenue'])} |\n"
            f"| ROI | {roi_first} | {roi_second} |\n"
        )

        spend = first if first["budget"] > second["budget"] else second
        earn = first if first["revenue"] > second["revenue"] else second
        roi_a = first.get("roi") or 0
        roi_b = second.get("roi") or 0
        efficient = first if roi_a > roi_b else second
        lagging = second if efficient is first else first

        lines = [table, "Bacaan cepat:"]
        lines.append(
            f"- **{spend['title']}** mengeluarkan budget lebih besar, "
            f"selisihnya {utils.format_currency(abs(first['budget'] - second['budget']))}."
        )
        lines.append(
            f"- Dari sisi pendapatan, **{earn['title']}** unggul dengan revenue "
            f"{utils.format_currency(abs(first['revenue'] - second['revenue']))} lebih tinggi."
        )
        if roi_a and roi_b:
            lines.append(
                f"- Efisiensi jatuh ke **{efficient['title']}**: setiap 1 dolar budget menghasilkan "
                f"sekitar {max(roi_a, roi_b):.2f} dolar revenue, dibanding "
                f"{min(roi_a, roi_b):.2f} dolar pada **{lagging['title']}**."
            )
            if min(roi_a, roi_b) < 1:
                lines.append(
                    f"- **{lagging['title']}** belum menutup budgetnya dari revenue yang tercatat."
                )
        lines.append(
            f"\nJadi, kalau fokusnya skala pendapatan absolut, **{earn['title']}** menang; "
            f"kalau fokusnya efisiensi modal, **{efficient['title']}** lebih menarik."
        )
        lines.append(
            f"\nMau saya cari film lain dengan ROI tinggi, atau lihat plot salah satu dari keduanya?"
        )
        return "\n".join(lines)

    def _format_filter(self, genre: str, start: int, end: int, records: list[dict]) -> str:
        if not records:
            return (
                f"Tidak ada film **{genre}** pada rentang {start}–{end} yang masuk kriteria. "
                "Coba lebarkan rentang tahun atau pilih genre lain."
            )

        ratings = [float(item.get("vote_average") or 0) for item in records]
        average = sum(ratings) / len(ratings)
        top = records[0]
        lines = [
            f"Saya menemukan {len(records)} film **{genre}** pada {start}–{end}. "
            f"Rata-rata ratingnya {average:.1f}; yang paling menonjol **{top['title']}** "
            f"({self._year(top)}) dengan rating {float(top.get('vote_average') or 0):.1f}."
        ]

        genre_counter: Counter[str] = Counter()
        for item in records:
            row = self._row_by_id(item.get("id"))
            if row is not None:
                genre_counter.update(row.get("genres_list") or [])

        lines.append("\nSorotan:")
        for item in records[:5]:
            row = self._row_by_id(item.get("id"))
            genres = row.get("genres_list") if row is not None else []
            suffix = f" · {', '.join(genres[:2])}" if genres else ""
            lines.append(
                f"- **{item['title']}** ({self._year(item)}) · rating "
                f"{float(item.get('vote_average') or 0):.1f}{suffix}"
            )

        if len(records) > 5:
            lines.append(f"- dan {len(records) - 5} film lain di daftar lengkap.")
        if genre_counter:
            other = [name for name, _ in genre_counter.most_common(3) if name != genre]
            if other:
                lines.append(
                    f"\nMenariknya, banyak hasil juga menyentuh genre {', '.join(other)}. "
                    f"Jadi label **{genre}** di sini sering bercampur dengan nuansa genre lain."
                )
        lines.append(
            "\nDaftar ini diurutkan berdasarkan rating, jadi film populer dengan rating lebih rendah "
            "bisa tidak muncul. Mau saya carikan film mirip salah satunya, atau bandingkan dua film di daftar ini?"
        )
        return "\n".join(lines)

    def _format_plot(self, result: dict) -> str:
        row = self._row_for(result.get("title", ""))
        year = self._year(row) if row is not None else "—"
        genres = row.get("genres_list")[:3] if row is not None and row.get("genres_list") else []
        rating = float(row.get("vote_average") or 0) if row is not None else 0.0
        lines = [
            f"**{result['title']}** ({year})"
            + (f" bergenre {', '.join(genres)}" if genres else "")
            + (f" dengan rating {rating:.1f}." if row is not None else ".")
        ]
        if result.get("tagline"):
            lines.append(f"> *{result['tagline']}*")
        lines.append(result.get("overview") or "Overview tidak tersedia di dataset.")
        lines.append(
            "\nOverview ini bisa jadi pintu masuk untuk membahas tema, tone, atau genre-nya. "
            "Mau saya carikan film dengan nuansa serupa?"
        )
        return "\n".join(lines)

    def _format_semantic(self, question: str, frame: pd.DataFrame) -> str:
        if frame.empty:
            return "Tidak ada film yang cocok dengan deskripsi tersebut. Coba kata kunci lain."
        query_terms = {
            term
            for term in re.findall(r"[a-z]{4,}", utils.normalize_query(question))
            if term not in THEME_STOPWORDS
        }
        topic = re.sub(
            r"^\s*(film|movie)\s+(dengan\s+tema|tema|tentang|about|bertema|mengenai)\s+",
            "",
            question,
            flags=re.IGNORECASE,
        ).strip() or question
        genre_counter: Counter[str] = Counter()
        lines = [
            f"Saya mencari film yang secara konten paling dekat dengan **{topic}**. "
            "Peringkat ini berasal dari embedding overview dan tagline, bukan dari popularitas."
        ]
        lines.append("")
        for position, (_, row) in enumerate(frame.head(self.top_k).iterrows(), start=1):
            year = int(row["release_year"]) if pd.notna(row.get("release_year")) else "—"
            genres = row.get("genres_list") or []
            genre_counter.update(genres)
            content = f"{row.get('content') or ''} {row.get('overview') or ''}".lower()
            matched = [term for term in query_terms if term in content]
            if matched:
                reason = f"overview-nya menyebut {', '.join(sorted(set(matched))[:3])}"
            elif genres:
                reason = f"genrenya ({', '.join(genres[:2])}) sejalan dengan deskripsi"
            else:
                reason = "tema dan tone overview-nya berdekatan"
            score = float(row.get("score") or 0)
            lines.append(
                f"{position}. **{row['title']}** ({year}) · rating "
                f"{float(row.get('vote_average') or 0):.1f} · skor {score:.3f}"
            )
            lines.append(f"   Relevan karena {reason}.")
            overview = (row.get("overview") or "").strip()
            if overview:
                snippet = overview[:220] + ("…" if len(overview) > 220 else "")
                lines.append(f"   {snippet}")

        common = [genre for genre, _ in genre_counter.most_common(2)]
        if common:
            lines.append(
                f"\nHasil ini condong ke genre {', '.join(common)}. "
                "Skor di atas 0.5 biasanya sudah cukup dekat; skor 0.3–0.5 masih bisa relevan "
                "kalau temanya memang abstrak."
            )
        lines.append(
            "\nKalau salah satu terasa pas, saya bisa lanjut ke plot atau cari film yang lebih mirip dengannya."
        )
        return "\n".join(lines)

    def _suggestions(self, trace: list[dict[str, Any]], question: str) -> list[str]:
        tool = trace[-1].get("tool") if trace else None
        args = trace[-1].get("args", {}) if trace else {}
        data = self._last_results.get(tool)
        titles = self._titles_from(data)
        options: list[str] = []

        if tool == "recommend_similar_movies":
            reference = args.get("title") or ""
            if titles:
                options.append(f"Apa plot {titles[0]}?")
                if reference and reference.lower() != titles[0].lower():
                    options.append(f"Bandingkan budget {reference} dan {titles[0]}")
            genre = self._genre_of(titles[0]) if titles else self._genre_of(reference)
            if genre:
                options.append(f"Film {genre} terbaik")
        elif tool == "compare_movies_budget":
            first, second = args.get("title1", ""), args.get("title2", "")
            if first:
                options.append(f"Apa plot {first}?")
            if second:
                options.append(f"Film mirip {second}")
            genre = self._genre_of(first) if first else None
            if genre:
                options.append(f"Film {genre} terbaik")
        elif tool == "filter_by_genre_and_year":
            if titles:
                options.append(f"Apa plot {titles[0]}?")
            if len(titles) >= 2:
                options.append(f"Bandingkan budget {titles[0]} dan {titles[1]}")
            genre = args.get("genre")
            if genre:
                options.append(f"Film mirip {titles[0]}" if titles else f"Film {genre} terbaik")
        elif tool == "answer_about_plot":
            title = args.get("title") or (titles[0] if titles else "")
            if title:
                options.append(f"Film mirip {title}")
                genre = self._genre_of(title)
                if genre:
                    options.append(f"Film {genre} terbaik")
                    options.append(f"Cari film {genre} rating tertinggi")
        else:
            if titles:
                options.append(f"Apa plot {titles[0]}?")
                options.append(f"Film mirip {titles[0]}")
                genre = self._genre_of(titles[0])
                if genre:
                    options.append(f"Film {genre} terbaik")

        if not options:
            options = [
                "Rekomendasi film sci-fi mirip Interstellar",
                "Bandingkan budget Avatar dan Titanic",
                "Film action terbaik tahun 2010-2015",
            ]

        unique: list[str] = []
        for option in options:
            if option and option.lower() != question.lower() and option not in unique:
                unique.append(option)
        return unique[:3]

    def _titles_from(self, data: Any) -> list[str]:
        if isinstance(data, list):
            return [str(item["title"]) for item in data if isinstance(item, dict) and item.get("title")]
        if isinstance(data, dict):
            if "film_1" in data and "film_2" in data:
                return [data["film_1"]["title"], data["film_2"]["title"]]
            if data.get("title"):
                return [str(data["title"])]
        return []

    def _genre_of(self, title: str) -> str | None:
        row = self._row_for(title)
        if row is None:
            return None
        genres = row.get("genres_list") or []
        return genres[0] if genres else None

    def _similarity_reason(self, reference: pd.Series | None, candidate: pd.Series) -> str:
        if reference is None:
            return "Kedekatan datang dari tema dan tone overview."
        ref_genres = set(reference.get("genres_list") or [])
        cand_genres = set(candidate.get("genres_list") or [])
        shared = sorted(ref_genres & cand_genres)
        ref_terms = self._theme_terms(reference.get("overview") or "")
        cand_terms = self._theme_terms(candidate.get("overview") or "")
        shared_terms = sorted(ref_terms & cand_terms)

        parts: list[str] = []
        if shared:
            parts.append(f"berbagi genre {', '.join(shared[:3])}")
        if shared_terms:
            parts.append(f"overview keduanya menyoroti {', '.join(shared_terms[:3])}")
        if not parts:
            return "Kedekatan terutama datang dari tone dan pola cerita di overview, bukan genre yang sama."
        return "Masuk akal karena " + " dan ".join(parts) + "."

    def _theme_terms(self, text: str) -> set[str]:
        return {
            word
            for word in re.findall(r"[a-z]{5,}", text.lower())
            if word not in THEME_STOPWORDS
        }

    def _row_for(self, title: str) -> pd.Series | None:
        return utils.find_movie(title, self.df)

    def _id_key(self, value: Any) -> str:
        try:
            return str(int(float(value)))
        except (TypeError, ValueError):
            return str(value)

    def _row_by_id(self, movie_id: Any) -> pd.Series | None:
        if movie_id is None:
            return None
        index = self._id_index.get(self._id_key(movie_id))
        if index is None:
            return None
        return self.df.loc[index]

    def _year(self, item: Any) -> str:
        if item is None:
            return "—"
        value = item.get("release_year") if isinstance(item, dict) else item.get("release_year")
        if pd.isna(value):
            return "—"
        try:
            return str(int(float(value)))
        except (TypeError, ValueError):
            return "—"
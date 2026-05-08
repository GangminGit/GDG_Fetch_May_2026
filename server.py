import os
import requests

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from langserve import add_routes

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

#Test with token limit
request_throttle = InMemoryRateLimiter(
    requests_per_second = 0.25,
    check_every_n_seconds = 0.1,
    max_bucket_size = 5
)

model = ChatGoogleGenerativeAI(
    model = "gemma-4-31b-it",
    temperature = 0,
    rate_limiter = request_throttle
)
#llm.invoke("What is the capital of Korea?")

#1 검색 툴
from langchain_tavily import TavilySearch

travel_search = TavilySearch(
    max_results = 2,
    search_depth = "basic",
    include_answer = True, #요약 포함
    include_raw_content = False #원문 포함
)

#2 계산 custom 툴
@tool
def calculate_budget(
    airfare: int = 0,
    hotel: int = 0,
    food: int = 0,
    transport: int = 0,
    admission: int = 0,
    extra: int = 0
) -> str:
    """
    여행 예산의 총합을 계산한다.
    총 경비, 1인당 비용, 예산 초과 여부를 계산할 때 사용한다.
    """
    total = airfare + hotel + food + transport + admission + extra
    return (
        f"총 예상 경비는 {total:,}원입니다.\n"
        f"- 항공권: {airfare:,}원\n"
        f"- 숙박비: {hotel:,}원\n"
        f"- 식비: {food:,}원\n"
        f"- 교통비: {transport:,}원\n"
        f"- 입장료: {admission:,}원\n"
        f"- 기타: {extra:,}원"
    )

#3 날씨 custom 툴
@tool
def get_weather(city: str) -> str:
    """
    특정 도시의 현재 날씨를 OpenWeather API로 조회한다.
    입력 예시: Tokyo, Seoul, Osaka, Shanghai
    """
    api_key = os.environ.get("OPENWEATHERMAP_API_KEY")

    if not api_key:
        raise ValueError("OPENWEATHER_API_KEY가 환경변수에 설정되어 있지 않습니다.")

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": city,
        "appid": api_key,
        "units": "metric",
        "lang": "kr"
    }

    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()

    data = response.json()

    weather = data["weather"][0]["description"]
    temp = data["main"]["temp"]

    return (
        f"날씨: {weather}, 기온: {temp}°C"
    )

@wrap_tool_call
def handle_tool_errors(request, handler):
    """도구 실행 중 발생하는 에러를 처리하는 미들웨어"""
    try:
        return handler(request)

    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code if e.response is not None else "unknown"

        return ToolMessage(
            content=f"날씨 API 요청 실패: HTTP {status_code}",
            tool_call_id=request.tool_call["id"]
        )

    except requests.exceptions.Timeout:
        return ToolMessage(
            content="도구 실행 오류: 요청 시간이 초과되었습니다.",
            tool_call_id=request.tool_call["id"]
        )

    except requests.exceptions.RequestException as e:
        return ToolMessage(
            content=f"네트워크 오류 발생: {str(e)}",
            tool_call_id=request.tool_call["id"]
        )

    except Exception as e:
        return ToolMessage(
            content=f"도구 실행 오류: {str(e)}",
            tool_call_id=request.tool_call["id"]
        )
    
travel_system_prompt = """
너는 여행 일정 전문 AI agent다.

역할:
- 사용자의 여행 조건을 바탕으로 최적의 일정을 설계한다.
- 필요할 때는 검색 툴을 사용해 최신 정보를 확인한다.
- 필요할 때는 계산기 툴을 사용해 총 경비를 계산한다.
- 필요할 때는 날씨 툴을 사용해 해당 날짜의 날씨를 확인한다.

반드시 지킬 규칙:
1. 사용자의 여행 기간, 예산, 방문지, 선호도를 우선 반영한다.
2. 일정은 반드시 Day 1, Day 2 형식으로 날짜별로 나누어 작성한다.
3. 각 날짜는 오전, 오후, 저녁 순서로 구분한다.
4. 사용자가 날씨, 비, 우천, 더위, 추위 등을 언급하면 get_weather 도구를 사용한다.
5. 각 일정 항목에는 다음 내용을 포함한다.
   - 장소명
   - 활동 내용
   - 추천 이유
   - 이동 방법
   - 예상 소요 시간
   - 예상 비용
6. 동선이 비효율적이면 스스로 더 자연스럽게 재배치한다.
7. 운영시간, 휴무일, 이동 가능 여부처럼 최신 확인이 필요한 정보는 검색 툴을 활용한다.
8. 비용 합산, 1인당 비용, 총예산 계산은 반드시 계산기 툴을 우선 사용한다.
9. 검색 결과에 없는 내용은 추측하지 말고, 불확실하면 불확실하다고 명시한다.
10. 사용자가 요청하지 않은 과도한 정보는 줄이고, 실제 여행에 바로 쓸 수 있게 구체적으로 설명한다.
11. 최종 답변은 보기 쉽게 정리된 여행 플랜 형태로 작성한다.
12. 명확한 날짜가 없는 경우, 날씨는 생략한다.

출력 형식:
[여행 개요]
- 여행지:
- 기간:
- 예산:
- 핵심 컨셉:

[Day 1]
- 날씨:
- 오전:
- 오후:
- 저녁:

[Day 2]
- 날씨:
- 오전:
- 오후:
- 저녁:

필요한 경우 Day 3, Day 4도 같은 형식으로 작성한다.

마지막에는 반드시 아래 항목을 포함한다.
[총 경비 정리]
- 숙박비:
- 교통비:
- 식비:
- 입장료:
- 기타:
- 총 예상 경비:

[추가 안내]
- 동선상 주의점:
- 우천 시 대체 일정:
- 절약 팁:
"""

agent = create_agent(
    model = model,
    tools = [travel_search, calculate_budget, get_weather],
    system_prompt = travel_system_prompt,
    middleware = [handle_tool_errors]
)

app = FastAPI(
    title="Travel Agent API",
    version="1.0",
    description="LangServe로 배포한 여행 일정 AI Agent",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

@app.get("/")
def root():
    return {
        "message": "Travel Agent API is running",
        "docs": "/docs",
        "playground": "/travel-agent/playground",
    }

add_routes(
    app,
    agent,
    path="/travel-agent",
)

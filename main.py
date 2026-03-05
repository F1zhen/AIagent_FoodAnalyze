import os
from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()

#llm
llm = init_chat_model(
    os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
    model_provider="ollama",
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)
#pydantic

class ProductAnalysis(BaseModel):
    category: Literal["healthy", "balanced", "high_calorie", "indulgent", "unknown"] = Field(
        description="Категория продукта по полезности"
    )
    health_score: float = Field(
        ge=0, le=10,
        description="Оценка полезности от 0 (вредный) до 10 (очень полезный)"
    )
    summary: str = Field(
        description="Краткое объяснение оценки (1-2 предложения)"
    )
    flags: list[str] = Field(
        default_factory=list,
        description="Дополнительные флаги от AI, например: conflicts_with_allergen, low_nutrition и т.д."
    )


structured_llm = llm.with_structured_output(ProductAnalysis)



class State(TypedDict):
    messages: Annotated[list, add_messages]
    product_id: int
    name: str
    description: str
    user_preferences: list[str]
    user_allergens: list[str]
    protein: float
    fat: float
    carbs: float
    kcal: float
    # Выходные поля
    category: str
    health_score: float
    flags: list[str]
    summary: str
    errors: list[str]



def validate_product(state: State) -> dict:
    """Проверяет наличие и корректность обязательных полей."""
    errors: list[str] = list(state.get("errors") or [])

    required_fields = ["name", "protein", "fat", "carbs", "kcal"]
    for field in required_fields:
        if state.get(field) is None:
            errors.append(f"missing_{field}")

    for field in ["protein", "fat", "carbs", "kcal"]:
        value = state.get(field)
        if value is None:
            continue  # уже добавили missing_ выше
        try:
            if float(value) < 0:
                errors.append(f"negative_{field}")
        except (TypeError, ValueError):
            errors.append(f"invalid_{field}")

    preferences = state.get("user_preferences")
    allergens = state.get("user_allergens")
    if preferences is not None and not isinstance(preferences, list):
        errors.append("invalid_user_preferences")
    if allergens is not None and not isinstance(allergens, list):
        errors.append("invalid_user_allergens")

    return {"errors": errors}


def derive_flags(state: State) -> dict:
    """Добавляет rule-based флаги на основе нутриентов и аллергенов."""
    flags: list[str] = list(state.get("flags") or [])

    protein = float(state.get("protein") or 0)
    fat     = float(state.get("fat")     or 0)
    carbs   = float(state.get("carbs")   or 0)
    kcal    = float(state.get("kcal")    or 0)

    if protein >= 15:
        flags.append("high_protein")
    if fat >= 20:
        flags.append("high_fat")
    if carbs >= 25:
        flags.append("high_carbs")
    if kcal >= 300:
        flags.append("high_kcal")
    if protein >= 15 and fat < 10 and carbs < 20:
        flags.append("lean_protein_source")

    product_text = f"{state.get('name', '')} {state.get('description', '')}".lower()
    user_allergens = [
        str(a).strip().lower()
        for a in (state.get("user_allergens") or [])
        if str(a).strip()
    ]
    for allergen in user_allergens:
        if allergen in product_text:
            flags.append(f"contains_allergen_{allergen.replace(' ', '_')}")

    return {"flags": sorted(set(flags))}


def analyze_product(state: State) -> dict:
    """Отправляет данные продукта в LLM и получает структурированный анализ."""
    prompt = f"""
Ты — диетолог-аналитик. Оцени пищевой продукт и верни структурированный анализ.

Продукт:
  Название: {state.get("name", "")}
  Описание: {state.get("description", "")}
  Белки: {state.get("protein", 0)} г
  Жиры: {state.get("fat", 0)} г
  Углеводы: {state.get("carbs", 0)} г
  Калорийность: {state.get("kcal", 0)} ккал

Пользователь:
  Предпочтения: {state.get("user_preferences", [])}
  Аллергены: {state.get("user_allergens", [])}

Уже выявленные rule-based флаги: {state.get("flags", [])}

Инструкции:
- Если продукт содержит аллерген пользователя — обязательно упомяни в summary и добавь флаг conflicts_with_allergen.
- Учитывай предпочтения пользователя при выставлении health_score.
- Добавляй AI-флаги только если они несут новую информацию (не дублируй rule-based флаги).
"""

    try:
        result: ProductAnalysis = structured_llm.invoke(prompt)
    except Exception as e:
        # При ошибке LLM — возвращаем fallback, не ломаем граф
        return {
            "category": "unknown",
            "health_score": 0.0,
            "summary": f"Ошибка анализа: {e}",
            "flags": sorted(set(list(state.get("flags") or []) + ["llm_error"])),
        }

    # Мержим AI-флаги с rule-based флагами
    merged_flags = sorted(set(list(state.get("flags") or []) + list(result.flags)))

    return {
        "category":     result.category,
        "health_score": result.health_score,
        "summary":      result.summary,
        "flags":        merged_flags,
    }



def route_after_validate(state: State) -> Literal["derive_flags", "end"]:
    if state.get("errors"):
        return "end"
    return "derive_flags"



graph_builder = StateGraph(State)

graph_builder.add_node("validate_product", validate_product)
graph_builder.add_node("derive_flags",     derive_flags)
graph_builder.add_node("analyze_product",  analyze_product)

graph_builder.add_edge(START, "validate_product")
graph_builder.add_conditional_edges(
    "validate_product",
    route_after_validate,
    {
        "derive_flags": "derive_flags",
        "end":          END,
    },
)
graph_builder.add_edge("derive_flags",    "analyze_product")
graph_builder.add_edge("analyze_product", END)

graph = graph_builder.compile()



if __name__ == "__main__":
    test_product = {
        "product_id":       42,
        "name":             "Греческий йогурт с орехами",
        "description":      "Йогурт из цельного молока с грецкими орехами и мёдом",
        "protein":          10.0,
        "fat":              8.0,
        "carbs":            18.0,
        "kcal":             185.0,
        "user_preferences": ["high_protein", "low_sugar"],
        "user_allergens":   ["орехи", "молоко"],
    }

    result = graph.invoke(test_product)

    print("\n=== Результат анализа ===")
    print(f"Категория:    {result.get('category')}")
    print(f"Health score: {result.get('health_score')}/10")
    print(f"Флаги:        {result.get('flags')}")
    print(f"Вывод:        {result.get('summary')}")
    print(f"Ошибки:       {result.get('errors')}")


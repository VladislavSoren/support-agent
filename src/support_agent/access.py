from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from support_agent.domain import NotFound

Role = Literal["support", "specialist"]


@dataclass(frozen=True)
class Actor:
    id: str
    role: Role = "support"

    def can_read(self, access_role: Role) -> bool:
        return access_role == "support" or self.role == access_role


LOCAL_ACTOR = Actor("local-operator")


class Employee(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    role: Role = "support"
    token: SecretStr = Field(min_length=1)

    @property
    def actor(self) -> Actor:
        return Actor(self.id, self.role)


def require_case(row, actor: Actor, message: str = "Обращение не найдено"):
    if row is None or row.owner_id != actor.id or not actor.can_read(row.access_role):
        raise NotFound(message)
    return row

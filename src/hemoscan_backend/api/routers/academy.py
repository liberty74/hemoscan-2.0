"""Academy (plan §13): name the cell, see why, track typical mistakes (services/academy.py)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from ...db.base import get_session
from ...db.models import User
from ...schemas import (
    AcademyAnswerOut,
    AcademyAnswerRequest,
    AcademyLevelsOut,
    AcademyQuestionOut,
    AcademyStatsOut,
    AcademyTeamOut,
)
from ...security import Permission
from ...services import academy
from ..deps import get_current_user, require

router = APIRouter(prefix="/api/academy", tags=["academy"])


@router.get("/levels", response_model=AcademyLevelsOut, summary="Levels, their cells and the bank's sources")
def levels(_user: User = Depends(get_current_user)) -> AcademyLevelsOut:
    return AcademyLevelsOut(levels=academy.levels(), sources=academy.sources())


@router.get("/question", response_model=AcademyQuestionOut, summary="The next cell to name")
def question(
    level: Annotated[int, Query(ge=1, le=3)] = 1,
    session: Session = Depends(get_session),
    user: User = Depends(get_current_user),
) -> AcademyQuestionOut:
    try:
        item = academy.question(session, user, level)
    except academy.AcademyError as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error
    return AcademyQuestionOut(item_id=item.id, level=level, cells=list(academy.LEVELS[level]))


@router.get("/items/{item_id}/image", summary="The cell's picture", response_class=Response)
def image(item_id: str, _user: User = Depends(get_current_user)) -> Response:
    try:
        item = academy.item(item_id)
    except KeyError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such cell.") from error
    # The id is a hash of the bytes, so the picture never changes.
    return Response(
        item.path.read_bytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=604800, immutable"},
    )


@router.post("/answer", response_model=AcademyAnswerOut, summary="Answer; the label comes back with it")
def answer(
    payload: AcademyAnswerRequest,
    session: Session = Depends(get_session),
    user: User = Depends(get_current_user),
) -> AcademyAnswerOut:
    try:
        attempt = academy.answer(session, user, item_id=payload.item_id, level=payload.level, answer=payload.answer)
    except KeyError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such cell.") from error
    except academy.AcademyError as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error
    item = academy.item(attempt.item_id)
    return AcademyAnswerOut(
        correct=attempt.correct, cell=attempt.cell, answer=attempt.answer, subtype=item.subtype, source=item.source
    )


@router.get("/stats", response_model=AcademyStatsOut, summary="My results and typical mistakes")
def my_stats(session: Session = Depends(get_session), user: User = Depends(get_current_user)) -> AcademyStatsOut:
    return AcademyStatsOut.model_validate(academy.personal_stats(session, user))


@router.get("/team", response_model=AcademyTeamOut, summary="The laboratory's results (director)")
def team(
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.ACADEMY_TEAM_READ)),
) -> AcademyTeamOut:
    return AcademyTeamOut.model_validate(academy.team_stats(session, user.organization_id))

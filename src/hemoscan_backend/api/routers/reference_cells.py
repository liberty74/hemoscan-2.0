"""HemoAtlas reference cells shown next to a doubtful white cell (plan 15.1)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status

from ...db.models import User
from ...services import reference_cells
from ..deps import get_current_user

router = APIRouter(prefix="/api/reference-cells", tags=["reference-cells"])


@router.get("/{reference_id}/image", summary="A confirmed HemoAtlas reference cell's picture", response_class=Response)
def image(reference_id: str, _user: User = Depends(get_current_user)) -> Response:
    try:
        data = reference_cells.picture(reference_id)
    except reference_cells.ReferenceUnavailable as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    except KeyError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such reference cell.") from error
    # A reference id names one fixed picture of a fixed bank.
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=604800, immutable"})

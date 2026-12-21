from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.user import User
from app.schemas.conversation import (
    ChatMessageResponse,
    ConversationCreate,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationSummaryResponse,
    ConversationUpdate,
    MessageCreate,
)
from app.security import get_current_user
from app.services.conversation_service import ConversationService

router = APIRouter(prefix="/conversations", tags=["Chat & Conversations"])
conv_service = ConversationService()


@router.post("", response_model=ConversationDetailResponse, status_code=status.HTTP_201_CREATED)
def create_conversation_endpoint(
    body: ConversationCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Creates a new conversation, verifying repository ownership if repository_id is provided."""
    conv = conv_service.create_conversation(
        db=db,
        user_id=current_user.id,
        title=body.title,
        repository_id=body.repository_id,
    )
    return conv_service.get_conversation_detail(db, conv.id, current_user.id)


@router.get("", response_model=ConversationListResponse)
def list_conversations_endpoint(
    repository_id: int | None = Query(None, description="Filter by repository ID"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Lists conversations belonging strictly to the authenticated user."""
    items, total = conv_service.list_conversations(
        db=db,
        user_id=current_user.id,
        repository_id=repository_id,
        limit=limit,
        offset=offset,
    )
    return ConversationListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation_endpoint(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Retrieves a conversation and all its messages, strictly validating ownership."""
    return conv_service.get_conversation_detail(
        db=db,
        conversation_id=conversation_id,
        user_id=current_user.id,
    )


@router.post("/{conversation_id}/messages", response_model=ChatMessageResponse)
async def send_message_endpoint(
    conversation_id: int,
    body: MessageCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Sends a user message, retrieves fresh repository evidence, generates an evidence-grounded
    response with bounded history context, and returns the assistant reply.
    """
    _, assistant_msg = await conv_service.send_message(
        db=db,
        conversation_id=conversation_id,
        user_id=current_user.id,
        user_content=body.content,
    )
    return ChatMessageResponse.model_validate(assistant_msg)


@router.patch("/{conversation_id}", response_model=ConversationSummaryResponse)
def rename_conversation_endpoint(
    conversation_id: int,
    body: ConversationUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Renames an existing conversation ensuring ownership validation."""
    conv = conv_service.rename_conversation(
        db=db,
        conversation_id=conversation_id,
        user_id=current_user.id,
        new_title=body.title,
    )
    return ConversationSummaryResponse(
        id=conv.id,
        user_id=conv.user_id,
        repository_id=conv.repository_id,
        repository_name=conv.repository.full_name if conv.repository else None,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.delete("/{conversation_id}")
def delete_conversation_endpoint(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Safely deletes a conversation and all associated messages."""
    conv_service.delete_conversation(
        db=db,
        conversation_id=conversation_id,
        user_id=current_user.id,
    )
    return {"success": True, "id": conversation_id}

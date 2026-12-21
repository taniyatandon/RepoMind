from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.authorization import get_owned_repository
from app.config import settings
from app.database import get_db
from app.models.architecture import (
    ArchitectureChange,
    ArchitectureDiagram,
    ArchitectureEdge,
    ArchitectureNode,
    ArchitectureSnapshot,
    DiagramConversation,
)
from app.models.user import User
from app.schemas.architecture import (
    AnalyzeArchitectureRequest,
    ArchitectureChangeResponse,
    ArchitectureDiagramResponse,
    ArchitectureEdgeResponse,
    ArchitectureNodeResponse,
    ArchitectureSnapshotResponse,
    AskComponentQuestionRequest,
    CompareSnapshotsRequest,
    ComponentDependenciesResponse,
    ComponentDetailResponse,
    ComponentSourceResponse,
    DiagramConversationResponse,
    ExplainChangesRequest,
    GenerateCustomDiagramRequest,
    UpdateDiagramRequest,
)
from app.security import get_current_user
from app.services.architecture.diff_engine import (
    explain_architecture_changes,
    store_snapshot_diff_async,
)
from app.services.architecture.mermaid_generator import generate_custom_diagram
from app.services.architecture.mermaid_validator import validate_mermaid_code
from app.services.architecture.qa_service import (
    ask_component_question,
    clear_diagram_conversation,
    get_component_dependencies,
    get_component_details,
    get_component_source,
)
from app.services.architecture.snapshot_service import (
    ArchitectureAnalysisConflictError,
    analyze_repository_architecture,
    get_latest_completed_snapshot,
    graph_from_snapshot,
)
from app.services.github_client import GitHubAPIError, GitHubAuthError, GitHubRateLimitError


router = APIRouter(prefix="/architecture", tags=["Architecture Intelligence"])


def _require_enabled() -> None:
    if not settings.ARCHITECTURE_INTELLIGENCE_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Architecture Intelligence feature is currently disabled.",
        )


def _resolve_snapshot(
    db: Session,
    repository_id: int,
    snapshot_id: int | None = None,
) -> ArchitectureSnapshot:
    if snapshot_id is not None:
        snap = (
            db.query(ArchitectureSnapshot)
            .filter(
                ArchitectureSnapshot.id == snapshot_id,
                ArchitectureSnapshot.repository_id == repository_id,
            )
            .first()
        )
    else:
        snap = get_latest_completed_snapshot(db, repository_id)
    if not snap:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No architecture snapshot found for this repository. Run Analyze Architecture first.",
        )
    return snap


@router.get("/status")
def architecture_feature_status():
    return {
        "enabled": settings.ARCHITECTURE_INTELLIGENCE_ENABLED,
        "max_files": settings.ARCHITECTURE_MAX_FILES,
        "max_nodes_per_diagram": settings.ARCHITECTURE_MAX_NODES_PER_DIAGRAM,
    }


@router.post("/repositories/{repo_id}/analyze", response_model=ArchitectureSnapshotResponse)
async def analyze_repository(
    repo_id: int,
    payload: AnalyzeArchitectureRequest | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    repo = get_owned_repository(db, repo_id, current_user.id)
    req = payload or AnalyzeArchitectureRequest()
    try:
        snap = await analyze_repository_architecture(
            db=db,
            repository=repo,
            force_refresh=req.force_refresh,
            generate_diagrams=req.generate_diagrams,
            max_files=req.max_files,
            github_token=settings.GITHUB_TOKEN,
        )
    except ArchitectureAnalysisConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except GitHubRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=exc.message,
        ) from exc
    except GitHubAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=exc.message,
        ) from exc
    except GitHubAPIError as exc:
        http_code = exc.status_code if 400 <= exc.status_code < 600 else status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code=http_code, detail=exc.message) from exc
    return snap


@router.get("/repositories/{repo_id}/snapshots", response_model=list[ArchitectureSnapshotResponse])
def list_snapshots(
    repo_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    return (
        db.query(ArchitectureSnapshot)
        .filter(ArchitectureSnapshot.repository_id == repo_id)
        .order_by(ArchitectureSnapshot.version.desc(), ArchitectureSnapshot.id.desc())
        .all()
    )


@router.get("/repositories/{repo_id}/snapshots/latest", response_model=ArchitectureSnapshotResponse)
def get_latest_snapshot(
    repo_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    return _resolve_snapshot(db, repo_id, None)


@router.get("/repositories/{repo_id}/snapshots/{snapshot_id}", response_model=ArchitectureSnapshotResponse)
def get_snapshot(
    repo_id: int,
    snapshot_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    return _resolve_snapshot(db, repo_id, snapshot_id)


@router.get("/repositories/{repo_id}/snapshots/{snapshot_id}/graph")
def get_snapshot_graph(
    repo_id: int,
    snapshot_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    snap = _resolve_snapshot(db, repo_id, snapshot_id)
    nodes = db.query(ArchitectureNode).filter(ArchitectureNode.snapshot_id == snap.id).all()
    edges = db.query(ArchitectureEdge).filter(ArchitectureEdge.snapshot_id == snap.id).all()
    return {
        "snapshot": ArchitectureSnapshotResponse.model_validate(snap),
        "nodes": [ArchitectureNodeResponse.model_validate(n) for n in nodes],
        "edges": [ArchitectureEdgeResponse.model_validate(e) for e in edges],
    }


@router.get("/repositories/{repo_id}/diagrams", response_model=list[ArchitectureDiagramResponse])
def list_diagrams(
    repo_id: int,
    snapshot_id: int | None = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    target_snap = get_latest_completed_snapshot(db, repo_id) if snapshot_id is None else _resolve_snapshot(db, repo_id, snapshot_id)
    if not target_snap:
        return []
    return (
        db.query(ArchitectureDiagram)
        .filter(
            ArchitectureDiagram.repository_id == repo_id,
            ArchitectureDiagram.snapshot_id == target_snap.id,
        )
        .order_by(ArchitectureDiagram.is_custom.asc(), ArchitectureDiagram.id.asc())
        .all()
    )


@router.post("/repositories/{repo_id}/diagrams/custom", response_model=ArchitectureDiagramResponse)
async def create_custom_diagram(
    repo_id: int,
    payload: GenerateCustomDiagramRequest,
    snapshot_id: int | None = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    repo = get_owned_repository(db, repo_id, current_user.id)
    snap = _resolve_snapshot(db, repo_id, snapshot_id)
    graph = graph_from_snapshot(db, snap)

    generated = await generate_custom_diagram(
        graph=graph,
        prompt=payload.prompt,
        diagram_type=payload.diagram_type,
        scope_type=payload.scope_type,
        selected_modules=payload.selected_modules,
        selected_files=payload.selected_files,
        provider_mode=payload.provider_mode,
    )

    row = ArchitectureDiagram(
        repository_id=repo.id,
        snapshot_id=snap.id,
        diagram_type=generated.diagram_type,
        title=generated.title[:255],
        description=generated.description,
        scope=generated.scope,
        mermaid_code=generated.mermaid_code,
        is_custom=True,
        is_valid=generated.is_valid,
        validation_status=generated.validation_status,
        validation_errors=generated.validation_errors,
        repair_attempts=generated.repair_attempts,
        node_mapping=generated.node_mapping,
        citations=generated.citations,
        provider_info=generated.provider_info,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@router.patch("/repositories/{repo_id}/diagrams/{diagram_id}", response_model=ArchitectureDiagramResponse)
def update_diagram(
    repo_id: int,
    diagram_id: int,
    payload: UpdateDiagramRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    diag = (
        db.query(ArchitectureDiagram)
        .filter(
            ArchitectureDiagram.id == diagram_id,
            ArchitectureDiagram.repository_id == repo_id,
        )
        .first()
    )
    if not diag:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Diagram not found")

    check = validate_mermaid_code(payload.mermaid_code)
    if not check.is_valid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid Mermaid syntax: {'; '.join(check.errors)}",
        )

    if payload.title:
        diag.title = payload.title[:255]
    diag.mermaid_code = check.sanitized_code
    diag.is_valid = True
    diag.validation_status = "valid"
    diag.validation_errors = []
    db.commit()
    db.refresh(diag)
    return diag


@router.delete("/repositories/{repo_id}/diagrams/{diagram_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_diagram(
    repo_id: int,
    diagram_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    diag = (
        db.query(ArchitectureDiagram)
        .filter(
            ArchitectureDiagram.id == diagram_id,
            ArchitectureDiagram.repository_id == repo_id,
        )
        .first()
    )
    if not diag:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Diagram not found")
    db.delete(diag)
    db.commit()


@router.get("/repositories/{repo_id}/components/detail", response_model=ComponentDetailResponse)
def component_detail(
    repo_id: int,
    node_id: str = Query(...),
    snapshot_id: int | None = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    snap = _resolve_snapshot(db, repo_id, snapshot_id)
    details = get_component_details(db, repo_id, snap.id, node_id)
    if not details:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Component node not found in snapshot")
    return details


@router.get("/repositories/{repo_id}/components/dependencies", response_model=ComponentDependenciesResponse)
def component_dependencies(
    repo_id: int,
    node_id: str = Query(...),
    depth: int = Query(1, ge=-1, le=10),
    snapshot_id: int | None = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    snap = _resolve_snapshot(db, repo_id, snapshot_id)
    res = get_component_dependencies(db, repo_id, snap.id, node_id, depth=depth)
    if not res:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Component node not found in snapshot")
    return res


@router.get("/repositories/{repo_id}/components/source", response_model=ComponentSourceResponse)
async def component_source(
    repo_id: int,
    node_id: str = Query(...),
    snapshot_id: int | None = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    repo = get_owned_repository(db, repo_id, current_user.id)
    snap = _resolve_snapshot(db, repo_id, snapshot_id)
    res = await get_component_source(db, repo, snap.id, node_id, github_token=settings.GITHUB_TOKEN)
    if not res:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Component node not found in snapshot")
    return res


@router.get("/repositories/{repo_id}/components/conversation", response_model=DiagramConversationResponse | None)
def get_component_conversation(
    repo_id: int,
    node_id: str = Query(...),
    diagram_id: int | None = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    query = db.query(DiagramConversation).filter(
        DiagramConversation.user_id == current_user.id,
        DiagramConversation.repository_id == repo_id,
        DiagramConversation.node_stable_id == node_id,
    )
    if diagram_id is not None:
        query = query.filter(DiagramConversation.diagram_id == diagram_id)
    return query.order_by(DiagramConversation.updated_at.desc()).first()


@router.delete("/repositories/{repo_id}/components/conversation", status_code=status.HTTP_204_NO_CONTENT)
def delete_component_conversation(
    repo_id: int,
    node_id: str = Query(...),
    diagram_id: int | None = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    clear_diagram_conversation(db, current_user.id, repo_id, node_id, diagram_id=diagram_id)


@router.post("/repositories/{repo_id}/components/ask", response_model=DiagramConversationResponse)
async def ask_about_component(
    repo_id: int,
    payload: AskComponentQuestionRequest,
    node_id: str = Query(...),
    snapshot_id: int | None = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    repo = get_owned_repository(db, repo_id, current_user.id)
    snap = _resolve_snapshot(db, repo_id, snapshot_id)
    res = await ask_component_question(
        db=db,
        user_id=current_user.id,
        repository=repo,
        snapshot=snap,
        node_stable_id=node_id,
        question=payload.question,
        diagram_id=payload.diagram_id,
        provider_mode=payload.provider_mode,
        github_token=settings.GITHUB_TOKEN,
    )
    if not res:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Component node not found in snapshot")
    return res["conversation"]


@router.get("/repositories/{repo_id}/changes", response_model=list[ArchitectureChangeResponse])
def list_architecture_changes(
    repo_id: int,
    from_snapshot_id: int | None = Query(None),
    to_snapshot_id: int | None = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    query = db.query(ArchitectureChange).filter(ArchitectureChange.repository_id == repo_id)
    if from_snapshot_id is not None:
        query = query.filter(ArchitectureChange.from_snapshot_id == from_snapshot_id)
    if to_snapshot_id is not None:
        query = query.filter(ArchitectureChange.to_snapshot_id == to_snapshot_id)
    return query.order_by(ArchitectureChange.id.desc()).all()


@router.post("/repositories/{repo_id}/changes/compare", response_model=list[ArchitectureChangeResponse])
async def compare_snapshots(
    repo_id: int,
    payload: CompareSnapshotsRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    _resolve_snapshot(db, repo_id, payload.from_snapshot_id)
    _resolve_snapshot(db, repo_id, payload.to_snapshot_id)
    return await store_snapshot_diff_async(
        db=db,
        repository_id=repo_id,
        from_snapshot_id=payload.from_snapshot_id,
        to_snapshot_id=payload.to_snapshot_id,
    )


@router.post("/repositories/{repo_id}/changes/explain")
async def explain_snapshot_changes(
    repo_id: int,
    payload: ExplainChangesRequest | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_enabled()
    get_owned_repository(db, repo_id, current_user.id)
    req = payload or ExplainChangesRequest()
    snaps = (
        db.query(ArchitectureSnapshot)
        .filter(
            ArchitectureSnapshot.repository_id == repo_id,
            ArchitectureSnapshot.status == "completed",
        )
        .order_by(ArchitectureSnapshot.version.desc())
        .all()
    )
    if not snaps:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No completed architecture snapshots exist.")

    to_snap = _resolve_snapshot(db, repo_id, req.to_snapshot_id) if req.to_snapshot_id else snaps[0]
    from_snap = (
        _resolve_snapshot(db, repo_id, req.from_snapshot_id)
        if req.from_snapshot_id
        else (snaps[1] if len(snaps) > 1 else None)
    )

    if from_snap is None:
        return {
            "summary": f"Baseline snapshot v{to_snap.version} captured ({to_snap.files_analyzed} files analyzed). Run a second analysis after repository changes to compare.",
            "confirmed_changes": [],
            "inferred_risks": [],
            "unknowns": ["No prior completed snapshot exists for comparison."],
            "counts_by_type": {},
            "counts_by_category": {},
            "provider_info": {"provider": "deterministic_diff"},
        }

    changes = await store_snapshot_diff_async(
        db=db,
        repository_id=repo_id,
        from_snapshot_id=from_snap.id,
        to_snapshot_id=to_snap.id,
    )
    return await explain_architecture_changes(changes=changes, from_snapshot=from_snap, to_snapshot=to_snap)

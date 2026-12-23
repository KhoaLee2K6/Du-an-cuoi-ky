from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Integer,
    Real,
    SmallInteger,
    Text
)

from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Movie(Base):

    __tablename__ = "movies"

    movie_id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    title: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        index=True
    )

    genres: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default=""
    )

    average_rating: Mapped[float] = mapped_column(
        Real,
        nullable=False,
        default=0
    )

    rating_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0
    )


class MovieSimilarity(Base):

    __tablename__ = "movie_similarities"

    __table_args__ = (
        CheckConstraint("movie_id <> similar_movie_id"),
        CheckConstraint("similarity >= -1 AND similarity <= 1"),
    )

    movie_id: Mapped[int] = mapped_column(
        ForeignKey("movies.movie_id", ondelete="CASCADE"),
        primary_key=True
    )

    similar_movie_id: Mapped[int] = mapped_column(
        ForeignKey("movies.movie_id", ondelete="CASCADE"),
        primary_key=True
    )

    similarity: Mapped[float] = mapped_column(
        Real,
        nullable=False
    )

    common_raters: Mapped[int] = mapped_column(
        SmallInteger,
        nullable=False
    )

    rank: Mapped[int] = mapped_column(
        SmallInteger,
        nullable=False
    )